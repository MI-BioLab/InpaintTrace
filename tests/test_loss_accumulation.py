from itertools import accumulate
from types import SimpleNamespace
import unittest

from lightning import Fabric
import torch

from config.experiment_config import TrainingConfig
from model.impl.sparsevit import SparseViTModel
from train.loss.threshold_fp_loss import ThresholdFPLoss
from train.loss.tversky_loss import TverskyLoss
from train.trainer import Trainer


class TinySparseViT(SparseViTModel):
    """Use the production loss with a deterministic, samplewise backbone."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.target_size = (2, 2)
        self.model = torch.nn.Conv2d(3, 1, kernel_size=1)
        self.bce_loss = torch.nn.BCEWithLogitsLoss()
        self.tversky_loss = TverskyLoss()
        self.fp_threshold_loss = ThresholdFPLoss(only_real_images=True)
        with torch.no_grad():
            self.model.weight.fill_(0.3)
            self.model.bias.fill_(-0.2)


def example_batch(labels):
    images = torch.linspace(0, 1, len(labels) * 3 * 4 * 4).reshape(-1, 3, 4, 4)
    masks = torch.zeros(len(labels), 1, 4, 4)
    masks[torch.tensor(labels, dtype=torch.bool), :, :2, :2] = 1
    return {"image": images, "mask": masks, "label": torch.tensor(labels)}


def split_batch(batch, sizes):
    boundaries = list(accumulate(sizes, initial=0))
    return [
        {name: tensor[start:end] for name, tensor in batch.items()}
        for start, end in zip(boundaries, boundaries[1:])
    ]


def train_batches(fabric, batches, accumulation_steps):
    model = TinySparseViT()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    gradients = []

    def capture_gradients(optimizer, args, kwargs):
        gradients.append(
            {
                name: param.grad.detach().cpu().clone()
                for name, param in model.named_parameters()
            }
        )

    optimizer.register_step_pre_hook(capture_gradients)
    prepared_model, prepared_optimizer = fabric.setup(model, optimizer)
    scheduler = torch.optim.lr_scheduler.StepLR(prepared_optimizer, step_size=1)
    cfg = SimpleNamespace(
        training=TrainingConfig(
            epochs_per_window=1, gradient_accumulation_steps=accumulation_steps
        ),
        verbosity=set(),
    )
    trainer = Trainer(
        cfg,
        fabric,
        prepared_model,
        prepared_optimizer,
        scheduler=scheduler,
        scheduler_step_on="optimizer_step",
    )
    trainer.train_one_epoch(batches)
    return gradients, scheduler.last_epoch


class LossAccumulationTests(unittest.TestCase):
    def setUp(self):
        self.fabric = Fabric(accelerator="cpu", devices=1, precision="32-true")

    def test_equal_and_unequal_microbatches_match_one_batch(self):
        for sizes, labels in [
            ((2, 2), [1, 1, 1, 0]),
            ((4, 1), [1, 0, 0, 0, 1]),
        ]:
            with self.subTest(sizes=sizes):
                batch = example_batch(labels)
                expected, expected_steps = train_batches(self.fabric, [batch], 1)
                actual, steps = train_batches(self.fabric, split_batch(batch, sizes), 2)
                torch.testing.assert_close(actual, expected)
                self.assertEqual(steps, 1)
                self.assertEqual(steps, expected_steps)

    def test_zero_counts_and_partial_group_match_combined_batches(self):
        batch = example_batch([1, 1, 1, 1, 0, 0])
        expected, expected_steps = train_batches(
            self.fabric, split_batch(batch, (4, 2)), 1
        )
        actual, steps = train_batches(
            self.fabric, split_batch(batch, (2, 1, 1, 1, 1)), 3
        )
        torch.testing.assert_close(actual, expected)
        self.assertEqual(steps, 2)
        self.assertEqual(steps, expected_steps)
