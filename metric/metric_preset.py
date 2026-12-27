from metric.metric_manager import MetricManager
from torchmetrics.classification import (
    BinaryAveragePrecision,
    BinaryJaccardIndex,
    BinaryAccuracy,
    BinaryPrecision,
    BinaryRecall,
    BinaryF1Score,
    BinaryAUROC,
)
from metric.efficient_auroc import EfficientAUROC


def flatten_transform(preds, targets):
    return preds.view(-1), targets.view(-1).long()


def segmentation_metric_preset(
    metric_manager: MetricManager,
    threshold: float,
):
    """
    Add to Metric Manager with default segmenetation metrics.

    Args:
        metric_manager (MetricManager): the manager for handling metrics
    """
    metric_manager.add(
        "seg_iou", BinaryJaccardIndex(threshold=threshold), transform=flatten_transform
    )
    metric_manager.add(
        "seg_acc", BinaryAccuracy(threshold=threshold), transform=flatten_transform
    )
    metric_manager.add(
        "seg_precision",
        BinaryPrecision(threshold=threshold),
        transform=flatten_transform,
    )
    metric_manager.add(
        "seg_recall", BinaryRecall(threshold=threshold), transform=flatten_transform
    )
    metric_manager.add(
        "seg_f1", BinaryF1Score(threshold=threshold), transform=flatten_transform
    )
    # metric_manager.add("seg_ap", BinaryAveragePrecision(), flatten_transform)
    metric_manager.add(
        "seg_auroc",
        EfficientAUROC(num_bins=8192),
        transform=flatten_transform,
    )

    # from metric.patch_AUROC import PatchAUROC
    # metric_manager.add(
    #    "seg_patch_auroc",
    #    PatchAUROC(patch_size=16, positive_ratio_threshold=0.5)
    # )


def classification_metric_preset(metric_manager: MetricManager, threshold: float):
    """
    Add to Metric Manager with default classification metrics.

    Args:
        metric_manager (MetricManager): the manager for handling metrics
    """
    metric_manager.add("cls_acc", BinaryAccuracy(threshold=threshold))
    metric_manager.add("cls_precision", BinaryPrecision(threshold=threshold))
    metric_manager.add("cls_recall", BinaryRecall(threshold=threshold))
    metric_manager.add("cls_ap", BinaryAveragePrecision())
    metric_manager.add("cls_auroc", BinaryAUROC())
