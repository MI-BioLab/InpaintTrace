import torch
import torch.nn as nn


class ThresholdFPLoss(nn.Module):
    """
    Smooth false-positive penalty for negative pixels near or above a threshold.

    The penalty averages `sigmoid(10 * (p - threshold))` over eligible pixels.

    By default, the penalty is computed over all pixels where target == 0.

    If `only_real_images=True`, the penalty is computed only on images
    whose GT mask is completely empty (i.e. real images in this setup).

    Args:
        threshold: Probability threshold above which the extra penalty
            starts to apply.
        only_real_images: If True, compute the loss only on images with
            an empty GT mask.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        only_real_images: bool = False,
    ) -> None:
        super().__init__()

        self.threshold = threshold
        self.only_real_images = only_real_images

    def eligible_pixels(self, targets: torch.Tensor) -> torch.Tensor:
        """Return the negative pixels that contribute to the penalty mean."""
        negative_pixels = targets == 0
        if self.only_real_images:
            empty_masks = targets.flatten(1).sum(dim=1) == 0
            negative_pixels = negative_pixels.flatten(1) & empty_masks[:, None]
        return negative_pixels.reshape_as(targets)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        negative_pixels = self.eligible_pixels(targets)
        if not negative_pixels.any():
            return logits.new_tensor(0.0)

        negative_probs = probs[negative_pixels]

        k = 10
        return torch.sigmoid(k * (negative_probs - self.threshold)).mean()
