import unittest
from unittest.mock import patch

import torch
from torchmetrics.classification import BinaryAccuracy

from metric.metric_manager import MetricManager
from metric.metric_preset import (
    classification_metric_preset,
    segmentation_metric_preset,
)


class MetricSynchronizationTests(unittest.TestCase):
    def test_one_rank_group_computes_both_presets_locally(self):
        manager = MetricManager("cpu")
        segmentation_metric_preset(manager, threshold=0.5)
        classification_metric_preset(manager, threshold=0.5)
        preds = {"probabilities": torch.tensor([0.75, 0.25, 0.25, 0.75])}
        targets = torch.tensor([1, 0, 1, 1])

        manager.update(preds, targets)
        local_metrics = manager.compute()
        manager.reset()
        manager.update(preds, targets)
        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=1),
            patch(
                "torchmetrics.metric.gather_all_tensors",
                side_effect=AssertionError("One-rank metrics must not gather"),
            ),
        ):
            self.assertEqual(manager.compute(), local_metrics)

    def test_metric_uses_its_own_subgroup_size(self):
        # A one-rank subgroup can exist inside a larger world.
        subgroup = object()
        accuracy = BinaryAccuracy(process_group=subgroup)
        manager = MetricManager("cpu")
        manager.add("accuracy", accuracy)
        manager.update(
            {"probabilities": torch.tensor([0.75, 0.25])}, torch.tensor([1, 0])
        )

        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch(
                "torch.distributed.get_world_size",
                side_effect=lambda group=None: 1 if group is subgroup else 2,
            ),
            patch(
                "torchmetrics.metric.gather_all_tensors",
                side_effect=AssertionError("One-rank subgroups must not gather"),
            ),
        ):
            self.assertEqual(manager.compute(), {"accuracy": 1.0})
