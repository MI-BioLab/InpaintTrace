import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.

    Dice is computed only for samples with a non-empty
    ground-truth mask.

    Inputs:
        logits:  (B, 1, H, W)
        targets: (B, 1, H, W)
    """

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        probs = probs.flatten(1)
        targets = targets.flatten(1)

        has_positive = targets.sum(dim=1) > 0

        if not has_positive.any():
            return logits.new_tensor(0.0)

        probs = probs[has_positive]
        targets = targets[has_positive]

        intersection = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        return 1.0 - dice.mean()
