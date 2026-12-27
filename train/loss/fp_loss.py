import torch
import torch.nn as nn


class FPLoss(nn.Module):
    """
    False-positive penalty:

        mean(p^2)

    By default, the penalty is computed over all pixels where target == 0.

    If `only_real_images=True`, the penalty is computed only on images
    whose GT mask is completely empty (i.e. real images in this setup).

    Args:
        only_real_images: If True, compute the loss only on images with
            an empty GT mask.
    """

    def __init__(
        self,
        only_real_images: bool = False,
    ) -> None:
        super().__init__()

        self.only_real_images = only_real_images

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        if self.only_real_images:
            # A real image has no positive pixels in the GT mask.
            targets_flat = targets.flatten(1)
            real_images = targets_flat.sum(dim=1) == 0

            if not real_images.any():
                return logits.new_tensor(0.0)

            probs = probs[real_images]
            targets = targets[real_images]

        negative_pixels = targets == 0

        if not negative_pixels.any():
            return logits.new_tensor(0.0)

        negative_probs = probs[negative_pixels]

        return (negative_probs**2).mean()
