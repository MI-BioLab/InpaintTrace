import torch
import torch.nn as nn
import torch.nn.functional as F

from model.benchmark_model import (
    BenchmarkModel,
    LossOutput,
    ModelOutput,
)


class ConvBlock(nn.Module):
    """Two convolutional layers with GroupNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SimpleSegClsModel(BenchmarkModel):
    """
    Simple multi-task CNN for binary segmentation and classification.

    Input:
        Images with arbitrary original spatial dimensions.

    Internal input size:
        128 x 128.

    Outputs:
        segmentation_logits:
            (B, 1, H_original, W_original)

        segmentation_probabilities:
            (B, 1, H_original, W_original)

        classification_logits:
            (B, num_classes)

        classification_probabilities:
            (B,)
    """

    def __init__(
        self,
        input_channels: int = 3,
        num_classes: int = 1,
        segmentation_loss_weight: float = 1.0,
        classification_loss_weight: float = 1.0,
    ):
        super().__init__()

        if num_classes not in (1, 2):
            raise ValueError("num_classes must be 1 or 2")

        if segmentation_loss_weight < 0 or classification_loss_weight < 0:
            raise ValueError("Loss weights must be non-negative")

        self.num_classes = num_classes
        self.segmentation_loss_weight = segmentation_loss_weight
        self.classification_loss_weight = classification_loss_weight

        self.input_size = (128, 128)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # --------------------------------------------------
        # Encoder
        # --------------------------------------------------

        self.enc1 = ConvBlock(input_channels, 32)  # 128 x 128
        self.enc2 = ConvBlock(32, 64)  # 64 x 64
        self.enc3 = ConvBlock(64, 128)  # 32 x 32
        self.bottleneck = ConvBlock(128, 256)  # 16 x 16

        # --------------------------------------------------
        # Segmentation decoder
        # --------------------------------------------------

        self.dec3 = ConvBlock(256 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 64)
        self.dec1 = ConvBlock(64 + 32, 32)

        self.segmentation_head = nn.Conv2d(
            32,
            1,
            kernel_size=1,
        )

        # --------------------------------------------------
        # Classification head
        # --------------------------------------------------

        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    # ------------------------------------------------------
    # 1. Preprocess
    # ------------------------------------------------------

    def preprocess(self, batch):
        """
        Resize the input image to 128 x 128.

        Keep the original dimensions in context so that
        segmentation outputs can be resized back later.
        """

        original_size = batch.shape[-2:]

        x = batch.float()

        x = F.interpolate(
            x,
            size=self.input_size,
            mode="bilinear",
            align_corners=False,
        )

        context = {
            "original_size": original_size,
        }

        return x, context

    # ------------------------------------------------------
    # 2. Backbone
    # ------------------------------------------------------

    def backbone(self, batch):
        """
        Shared encoder followed by segmentation and
        classification heads.
        """

        # Encoder
        e1 = self.enc1(batch)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))

        features = self.bottleneck(self.pool(e3))

        # Segmentation decoder
        d3 = F.interpolate(
            features,
            size=e3.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(
            d3,
            size=e2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(
            d2,
            size=e1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        segmentation_logits = self.segmentation_head(d1)

        # Classification head
        classification_logits = self.classification_head(features)

        return {
            "segmentation_logits": segmentation_logits,
            "classification_logits": classification_logits,
        }

    # ------------------------------------------------------
    # 3. Postprocess
    # ------------------------------------------------------

    def postprocess(self, logits, context):
        """
        Resize segmentation logits to the original image size.

        Then apply sigmoid to segmentation and sigmoid/softmax
        to classification.
        """

        original_size = context["original_size"]

        segmentation_logits = logits["segmentation_logits"]
        classification_logits = logits["classification_logits"]

        # Restore segmentation spatial dimensions.
        segmentation_logits = F.interpolate(
            segmentation_logits,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )

        # Segmentation probabilities.
        segmentation_probabilities = torch.sigmoid(segmentation_logits)

        # Classification probabilities.
        if self.num_classes == 1:
            classification_probabilities = torch.sigmoid(
                classification_logits.squeeze(1)
            )

        else:
            classification_probabilities = torch.softmax(
                classification_logits,
                dim=1,
            )[:, 1]

        return ModelOutput(
            segmentation_logits=segmentation_logits,
            segmentation_probabilities=segmentation_probabilities,
            classification_logits=classification_logits,
            classification_probabilities=classification_probabilities,
        )

    # ------------------------------------------------------
    # 4. Compute loss
    # ------------------------------------------------------

    def compute_loss(
        self,
        model_output: ModelOutput,
        segmentation_target,
        classification_target,
    ):

        # Segmentation targets should be (B, 1, H, W).
        if segmentation_target.ndim == 3:
            segmentation_target = segmentation_target.unsqueeze(1)

        segmentation_target = segmentation_target.to(
            device=model_output.segmentation_logits.device,
            dtype=model_output.segmentation_logits.dtype,
        )

        if segmentation_target.shape != model_output.segmentation_logits.shape:
            raise ValueError(
                "Segmentation target and logits have incompatible shapes: "
                f"{tuple(segmentation_target.shape)} vs "
                f"{tuple(model_output.segmentation_logits.shape)}"
            )

        # Binary segmentation loss.
        segmentation_loss = F.binary_cross_entropy_with_logits(
            model_output.segmentation_logits,
            segmentation_target,
        )

        # Classification loss.
        classification_logits = model_output.classification_logits

        if self.num_classes == 1:

            classification_target = classification_target.to(
                device=classification_logits.device,
                dtype=classification_logits.dtype,
            ).reshape_as(classification_logits)

            classification_loss = F.binary_cross_entropy_with_logits(
                classification_logits,
                classification_target,
            )

        else:

            classification_target = classification_target.to(
                device=classification_logits.device,
                dtype=torch.long,
            ).reshape(-1)

            classification_loss = F.cross_entropy(
                classification_logits,
                classification_target,
            )

        # Weighted multi-task objective.
        total_loss = (
            self.segmentation_loss_weight * segmentation_loss
            + self.classification_loss_weight * classification_loss
        )

        return LossOutput(
            loss=total_loss,
            loss_dict={
                "seg_loss": segmentation_loss,
                "cls_loss": classification_loss,
            },
        )
