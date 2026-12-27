from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.loss.bce_dice_loss import BCEDiceLoss


class UNetSegCls(BenchmarkModel):

    def __init__(self, target_size=(256, 256), output_size=1):
        super().__init__()

        self.target_size = target_size

        self.unet = TinyUNetBackbone()

        assert output_size in [
            1,
            2,
        ], "output size not comaptible with binary classification"

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, output_size)
        )

    def preprocess(self, batch):

        original_size = batch.shape[-2:]

        x = F.interpolate(
            batch,
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
        )

        return x, original_size

    def backbone(self, batch):

        seg_logits, features = self.unet(batch)

        cls_logits = self.classifier(features)

        return seg_logits, cls_logits

    def postprocess(self, prediction, context):

        seg_logits, cls_logits = prediction

        seg_logits = F.interpolate(
            seg_logits,
            size=context,
            mode="bilinear",
            align_corners=False,
        )

        return ModelOutput(
            segmentation_logits=seg_logits,
            segmentation_probabilities=torch.sigmoid(seg_logits),
            classification_logits=cls_logits,
            classification_probabilities=torch.sigmoid(cls_logits),
        )

    def compute_loss(self, model_output, segmentation_target, classification_target):
        seg_loss_fn = BCEDiceLoss()
        seg_loss = seg_loss_fn(model_output.segmentation_logits, segmentation_target)
        cls_loss_fn = nn.BCEWithLogitsLoss()
        cls_loss = cls_loss_fn(
            model_output.classification_logits.squeeze(1), classification_target
        )
        return LossOutput(
            loss=seg_loss + cls_loss,
            loss_dict={"seg_loss": seg_loss, "cls_loss": cls_loss},
        )


class TinyUNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
        )

        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
        )

        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
        )

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)

        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
        )

        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)

        self.dec1 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
        )

        self.seg_head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):

        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        features = self.bottleneck(p2)

        u2 = self.up2(features)
        u2 = torch.cat([u2, e2], dim=1)

        d2 = self.dec2(u2)

        u1 = self.up1(d2)
        u1 = torch.cat([u1, e1], dim=1)

        d1 = self.dec1(u1)

        seg_logits = self.seg_head(d1)

        return seg_logits, features
