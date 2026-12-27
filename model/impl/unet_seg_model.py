from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
import torch.nn.functional as F
import torch.nn as nn
import torch

from train.loss.bce_dice_loss import BCEDiceLoss


class UNetSegModel(BenchmarkModel):
    def __init__(self, target_size=(256, 256)):
        super().__init__()
        self.target_size = target_size
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.bottleneck = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.up = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(32, 1, 1)

    def preprocess(self, batch):
        x = batch  # (B, C, H, W)
        x = F.interpolate(
            x,
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
        )
        context = {
            "height": batch.shape[2],
            "width": batch.shape[3],
        }
        return x, context

    def backbone(self, batch):
        e1 = self.enc1(batch)
        p1 = self.pool(e1)

        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        b = self.bottleneck(p2)

        u = self.up(b)
        u = torch.cat([u, e2], dim=1)

        d = self.dec(u)

        logits = self.out(d)

        return logits

    def postprocess(self, logits, context):
        h = context["height"]
        w = context["width"]
        seg_logits = F.interpolate(
            logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        return ModelOutput(
            segmentation_logits=seg_logits,
            segmentation_probabilities=torch.sigmoid(seg_logits),
        )

    def compute_loss(self, model_output, segmentation_target, classification_target):
        seg_loss_fn = BCEDiceLoss()
        seg_loss = seg_loss_fn(model_output.segmentation_logits, segmentation_target)
        return LossOutput(
            loss=seg_loss,
        )
