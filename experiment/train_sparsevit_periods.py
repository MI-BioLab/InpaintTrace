"""Train SparseViT and evaluate the past, next, and whole periods."""

import torch

from augmentation.pipeline.inpaint_augmentation_pipeline import (
    InpaintAugmentationPipeline,
)
from augmentation.transform.augmentation_transforms import (
    build_image_only_transform_1,
    build_image_only_transform_2,
    build_joint_resize,
    build_joint_transform_1,
    build_joint_transform_2,
)
from config.component_config import ComponentConfig
from config.experiment_config import (
    DatasetConfig,
    ExecutionConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    RuntimeConfig,
    SchedulerConfig,
    TestDataLoaderConfig,
    TrainDataLoaderConfig,
    TrainingConfig,
)
from data.collate_policy import StackCollate
from model.benchmark_model import LossOutput
from model.impl.sparsevit import SparseViTModel
from train.loss.bce_dice_loss import BCEDiceLoss
from window.strategy.next_period import NextPeriod
from window.strategy.past_period import PastPeriod
from window.strategy.whole_period import WholePeriod
from window.timeline import TIMELINE

DATASET_PATH = "/leonardo_scratch/fast/IscrC_IQGEN/datasets/hf_dataset"


class SparseViTBCEDiceModel(SparseViTModel):
    """Apply the same BCE–Dice objective as MVSSNet and Mesorch."""

    # The base model's counts belong to its BCE, Tversky, and FP objective.
    # This preset uses the same scalar-loss accumulation as the other models.
    accumulation_counts = None

    def __init__(self, checkpoint_path, target_size=(512, 512)):
        super().__init__(checkpoint_path, target_size)
        self.loss_fn = BCEDiceLoss(bce_weight=0.3, dice_weight=0.7)

    def compute_loss(self, model_output, segmentation_target, classification_target):
        target = self._resize_loss_target(segmentation_target)
        return LossOutput(loss=self.loss_fn(model_output.extras["seg_logits"], target))


DEVICES = 2

cfg = ExperimentConfig(
    experiment_name="train_sparsevit_periods",
    runtime=RuntimeConfig(
        accelerator="cuda",
        devices=DEVICES,
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed",
        float32_matmul_precision="high",
    ),
    train_dataset=DatasetConfig(
        name="training",
        dataset_path=DATASET_PATH,
        timeline=list(TIMELINE),
        window_strategy=ComponentConfig(builder=PastPeriod),
        selector=None,
    ),
    test_datasets=[
        DatasetConfig(
            name="past_period",
            dataset_path=DATASET_PATH,
            timeline=list(TIMELINE),
            window_strategy=ComponentConfig(builder=PastPeriod),
            selector=None,
        ),
        DatasetConfig(
            name="next_period",
            dataset_path=DATASET_PATH,
            timeline=list(TIMELINE),
            window_strategy=ComponentConfig(builder=NextPeriod),
            selector=None,
        ),
        DatasetConfig(
            name="whole_period",
            dataset_path=DATASET_PATH,
            timeline=list(TIMELINE),
            window_strategy=ComponentConfig(builder=WholePeriod),
            selector=None,
        ),
    ],
    execution=ExecutionConfig(
        skip_train=False,
        reuse_model_weights=True,
        restart_from_last_window=True,
        restart_from_last_completed_checkpoint=True,
        load_checkpoint_in_window=[],
    ),
    output=OutputConfig(
        result_folder="/leonardo_scratch/large/userexternal/spandol1/inpaintbench",
        save_masks_as_img=True,
        save_masks_as_np=False,
        save_masks_mode="window",
    ),
    train_dataloader=TrainDataLoaderConfig(
        batch_size=64 // DEVICES,
        sample_multiplier=4,
        train_transform=ComponentConfig(
            builder=InpaintAugmentationPipeline,
            kwargs={
                "image_only_transforms": [
                    build_image_only_transform_1(),
                    build_image_only_transform_2(),
                ],
                "joint_transforms": [
                    build_joint_transform_1(),
                    build_joint_transform_2(),
                    build_joint_resize(512, 512),
                ],
            },
        ),
        collate_policy=ComponentConfig(builder=StackCollate),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        class_balancing=True,
    ),
    test_dataloader=TestDataLoaderConfig(
        num_workers=0,
        pin_memory=False,
        class_balancing=True,
    ),
    model=ModelConfig(
        model=ComponentConfig(
            builder=SparseViTBCEDiceModel,
            kwargs={
                "checkpoint_path": r"/leonardo_work/IscrC_IQGEN/inpainting/model_checkpoint/sparsevit/sparsevit.pth"
            },
        ),
        optimizer=ComponentConfig(
            builder=torch.optim.AdamW,
            kwargs={"lr": 3e-5, "weight_decay": 1e-4},
        ),
        scheduler=SchedulerConfig(
            scheduler=ComponentConfig(
                builder=torch.optim.lr_scheduler.CosineAnnealingLR,
                kwargs={"eta_min": 1e-6},
            ),
            step_on="batch",
            resolve_kwargs=None,
        ),
    ),
    training=TrainingConfig(
        epochs_per_window=8,
        segmentation_threshold=0.5,
        classification_threshold=0.5,
        gradient_accumulation_steps=1,
    ),
    verbosity={"info", "debug", "warninig", "progress"},
)


if __name__ == "__main__":
    from main import main

    main(cfg)
