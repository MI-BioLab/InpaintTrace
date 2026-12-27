from typing import Tuple

from torch import Tensor
from torchmetrics.classification import BinaryAUROC


def compute_patch_predictions_and_labels(
    predictions: Tensor,  # (B, 1, H, W) probabilities in [0, 1]
    labels: Tensor,  # (B, 1, H, W) binary masks {0,1}
    patch_size: int = 16,
    positive_ratio_threshold: float = 0.5,
) -> Tuple[Tensor, Tensor]:
    """
    Convert pixel-level segmentation maps into patch-level predictions.

    Args:
        predictions:
            Sigmoid probabilities, shape (B, 1, H, W)

        labels:
            Ground-truth binary masks, shape (B, 1, H, W)

        patch_size:
            Patch side length (square patches)

        positive_ratio_threshold:
            A patch is considered positive if the ratio of manipulated
            pixels in the GT patch is > threshold.

            Examples:
                0.0   -> at least 1 manipulated pixel
                0.25  -> at least 25% manipulated pixels
                0.50  -> majority of pixels manipulated

    Returns:
        patch_scores:
            shape (N_patches,)
            mean predicted probability inside each patch

        patch_labels:
            shape (N_patches,)
            binary patch labels
    """

    if predictions.ndim != 4:
        raise ValueError(f"Expected predictions (B,1,H,W), got {predictions.shape}")

    if labels.ndim != 4:
        raise ValueError(f"Expected labels (B,1,H,W), got {labels.shape}")

    if predictions.shape != labels.shape:
        raise ValueError(
            f"Shape mismatch: predictions={predictions.shape}, labels={labels.shape}"
        )

    B, C, H, W = predictions.shape

    if C != 1:
        raise ValueError(f"Expected single-channel masks, got C={C}")

    # ensure divisible by patch_size
    H_crop = (H // patch_size) * patch_size
    W_crop = (W // patch_size) * patch_size

    predictions = predictions[:, :, :H_crop, :W_crop]
    labels = labels[:, :, :H_crop, :W_crop]

    # unfold into patches
    pred_patches = predictions.unfold(2, patch_size, patch_size).unfold(
        3, patch_size, patch_size
    )
    gt_patches = labels.unfold(2, patch_size, patch_size).unfold(
        3, patch_size, patch_size
    )

    # shapes:
    # (B, 1, nH, nW, patch_size, patch_size)

    # mean prediction per patch
    patch_scores = pred_patches.mean(dim=(-1, -2))

    # GT positive ratio per patch
    patch_positive_ratio = gt_patches.float().mean(dim=(-1, -2))

    patch_labels = (patch_positive_ratio > positive_ratio_threshold).long()

    # flatten all patches
    patch_scores = patch_scores.reshape(-1)
    patch_labels = patch_labels.reshape(-1)

    return patch_scores, patch_labels


class PatchAUROC(BinaryAUROC):
    """
    Patch-level AUROC metric for segmentation masks.

    Works like BinaryAUROC but:
    - input is pixel-level segmentation maps
    - internally converts them to patch-level predictions

    Example:
        metric = PatchAUROC(
            patch_size=16,
            positive_ratio_threshold=0.5
        )
    """

    def __init__(
        self,
        patch_size: int = 16,
        positive_ratio_threshold: float = 0.5,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.patch_size = patch_size
        self.positive_ratio_threshold = positive_ratio_threshold

    def update(self, preds: Tensor, target: Tensor) -> None:
        """
        Args:
            preds:
                shape (B,1,H,W), probabilities after sigmoid

            target:
                shape (B,1,H,W), binary GT mask
        """

        patch_scores, patch_labels = compute_patch_predictions_and_labels(
            predictions=preds,
            labels=target,
            patch_size=self.patch_size,
            positive_ratio_threshold=self.positive_ratio_threshold,
        )

        super().update(patch_scores, patch_labels)
