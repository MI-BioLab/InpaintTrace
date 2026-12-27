from train.loss.dice_loss import DiceLoss
from train.loss.focal_loss import FocalLoss
import torch.nn as nn


class FocalDiceLoss(nn.Module):
    """
    Focal + Dice loss.
    """

    def __init__(
        self,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ):
        super().__init__()

        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.dice = DiceLoss()

        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        focal_loss = self.focal(logits, targets)
        dice_loss = self.dice(logits, targets)

        return self.focal_weight * focal_loss + self.dice_weight * dice_loss
