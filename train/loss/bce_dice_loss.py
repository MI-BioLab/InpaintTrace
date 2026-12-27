from typing import Optional

import torch
import torch.nn as nn
from train.loss.dice_loss import DiceLoss


class BCEDiceLoss(nn.Module):
    """
    Combined BCE + Dice loss.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: Optional[float] = None,
    ) -> None:
        """
        Args:
            bce_weight (float): weight of the BCE loss.
            dice_weight (float): weight of the Dice loss.
            pos_weight: (Optiona[float]): a weight of positive examples for the BCE loss. Defaults to ``None``.
        """
        super().__init__()

        if pos_weight is not None:
            pos_weight = torch.tensor([pos_weight])
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss
