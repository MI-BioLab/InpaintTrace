import torch
import torch.nn as nn


class TverskyLoss(nn.Module):
    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    @staticmethod
    def eligible_images(targets: torch.Tensor) -> torch.Tensor:
        """Return the images that contribute to the Tversky mean."""
        return targets.flatten(1).sum(dim=1) > 0

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # Flatten each sample independently.
        probs = probs.reshape(probs.shape[0], -1)
        targets = targets.reshape(targets.shape[0], -1)

        # Only calculate Tversky on images that actually
        # contain an inpainted region.
        has_positive = self.eligible_images(targets)

        if not has_positive.any():
            return logits.new_tensor(0.0)

        # Select the same samples from both tensors.
        probs = probs[has_positive]
        targets = targets[has_positive]

        true_positive = (probs * targets).sum(dim=1)

        false_positive = (probs * (1.0 - targets)).sum(dim=1)

        false_negative = ((1.0 - probs) * targets).sum(dim=1)

        tversky = (true_positive + self.smooth) / (
            true_positive
            + self.alpha * false_positive
            + self.beta * false_negative
            + self.smooth
        )

        return 1.0 - tversky.mean()
