import torch
import torch.nn as nn

from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput


class DINOv3ClsLinearHead(BenchmarkModel):
    def __init__(
        self,
        model_name: str,
        repo_name: str,
        checkpoint_path: str,
        num_classes: int = 2,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        self.freeze_backbone = freeze_backbone

        # Load pretrained DINOv3 backbone
        self.encoder = torch.hub.load(
            repo_name,
            model_name,
            source="local",
            weights=checkpoint_path,
        )

        self.encoder.requires_grad_(not freeze_backbone)

        if freeze_backbone:
            self.encoder.eval()

        # Infer the dimension of the final DINOv3 output
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            features = self.encoder(dummy)
            embed_dim = features.shape[-1]

        # Linear classification head
        self.cls_head = nn.Linear(embed_dim, num_classes)

    def train(self, mode: bool = True):
        """Keep the frozen backbone in evaluation mode."""
        super().train(mode)

        if self.freeze_backbone:
            self.encoder.eval()

        return self

    def preprocess(self, batch):
        # DINOv3 accepts input sizes compatible with its patch size.
        return batch, {"size": batch.shape[-2:]}

    def backbone(self, batch):
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.encoder(batch)
        else:
            features = self.encoder(batch)

        # Classification only
        cls_logits = self.cls_head(features)

        return cls_logits

    def postprocess(self, logits, context):
        cls_logits = logits

        batch_size = cls_logits.shape[0]
        height, width = context["size"]

        # Black segmentation output with the original input dimensions
        seg_logits = cls_logits.new_zeros((batch_size, 1, height, width))

        seg_prediction = torch.zeros_like(seg_logits)

        return ModelOutput(
            segmentation_logits=seg_logits,
            segmentation_probabilities=seg_prediction,
            classification_logits=cls_logits,
            classification_probabilities=torch.softmax(cls_logits, dim=1)[:, 1],
        )

    def compute_loss(
        self,
        model_output,
        segmentation_target,
        classification_target,
    ):
        # Classification is the only task being optimized
        cls_loss = nn.functional.cross_entropy(
            model_output.classification_logits,
            classification_target.long(),
        )

        # Differentiable zero: safe to include in the total loss
        seg_loss = cls_loss * 0.0

        return LossOutput(
            loss=cls_loss + seg_loss,
            loss_dict={
                "seg_loss": seg_loss,
                "cls_loss": cls_loss,
            },
        )
