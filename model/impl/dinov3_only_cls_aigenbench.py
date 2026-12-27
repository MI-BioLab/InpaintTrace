import torch
import os
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from collections import OrderedDict

from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput


class DINOv3ClsAIGenBench(BenchmarkModel):

    def __init__(
        self,
        model_name: str,
        repo_name: str,
        checkpoint_path: str,
        num_classes: int = 1,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        if num_classes not in (1, 2):
            raise ValueError("num_classes must be 1 or 2")

        self.freeze_backbone = freeze_backbone
        self.num_classes = num_classes

        print("MODEL FILE:", os.path.abspath(__file__))
        print("REPO:", repo_name)
        print("MODEL:", model_name)
        print("CHECKPOINT:", checkpoint_path)
        print("Creating DINOv3 without pretrained weights...")

        # 1. Instantiate DINOv3 WITHOUT loading the original pretrained weights.
        self.encoder = torch.hub.load(
            repo_name,
            model_name,
            source="local",
            pretrained=False,
        )

        # 2. Load the fine-tuned Lightning checkpoint.
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        if "state_dict" not in checkpoint:
            raise KeyError("Expected a Lightning checkpoint containing 'state_dict'.")

        source_state = checkpoint["state_dict"]

        # 3. Extract backbone weights.
        backbone_state = OrderedDict(
            (
                key.removeprefix("model.backbone."),
                value,
            )
            for key, value in source_state.items()
            if key.startswith("model.backbone.")
        )

        if not backbone_state:
            raise RuntimeError("No model.backbone.* parameters found in checkpoint.")

        # 4. Load backbone weights.
        self.encoder.load_state_dict(
            backbone_state,
            strict=True,
        )

        print(f"Loaded {len(backbone_state)} backbone tensors.")

        # 5. Extract classification head weights.
        if "model.fc.weight" not in source_state:
            raise RuntimeError("model.fc.weight not found in checkpoint.")

        if "model.fc.bias" not in source_state:
            raise RuntimeError("model.fc.bias not found in checkpoint.")

        source_fc_weight = source_state["model.fc.weight"]
        source_fc_bias = source_state["model.fc.bias"]

        checkpoint_num_classes = source_fc_weight.shape[0]
        embed_dim = source_fc_weight.shape[1]

        print("Checkpoint FC weight:", tuple(source_fc_weight.shape))
        print("Checkpoint FC bias:", tuple(source_fc_bias.shape))

        # 6. Verify classification head dimensions.
        if checkpoint_num_classes != num_classes:
            raise ValueError(
                f"Checkpoint has {checkpoint_num_classes} output classes, "
                f"but num_classes={num_classes} was requested."
            )

        # 7. Create and load classification head.
        self.cls_head = nn.Linear(embed_dim, num_classes)

        self.cls_head.load_state_dict(
            {
                "weight": source_fc_weight,
                "bias": source_fc_bias,
            },
            strict=True,
        )

        print("Loaded fine-tuned classification head.")

        # 8. Freeze backbone if requested.
        self.encoder.requires_grad_(not freeze_backbone)

        if freeze_backbone:
            self.encoder.eval()

    def preprocess(self, batch):
        # DINOv3 accepts input sizes compatible with its patch size.
        # For aigenbench checkpoint, use 256x256
        # return batch, {"size": batch.shape[-2:]}

        context = {"size": batch.shape[-2:]}

        images = F.interpolate(
            batch,
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        )

        normalize = transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
        images = normalize(images)

        return images, context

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

        seg_logits = cls_logits.new_zeros((batch_size, 1, height, width))
        seg_prediction = torch.zeros_like(seg_logits)

        if self.num_classes == 1:
            # One logit -> probability of class 1
            cls_score = torch.sigmoid(cls_logits[:, 0])
        else:
            # Two logits -> probability of class 1
            cls_score = torch.softmax(cls_logits, dim=1)[:, 1]

        return ModelOutput(
            segmentation_logits=seg_logits,
            segmentation_probabilities=seg_prediction,
            classification_logits=cls_logits,
            classification_probabilities=cls_score,
        )

    def compute_loss(
        self,
        model_output,
        segmentation_target,
        classification_target,
    ):

        cls_logits = model_output.classification_logits

        if self.num_classes == 1:
            # BCEWithLogitsLoss expects target shape to match logits.
            # Targets must contain 0 or 1.
            cls_target = classification_target.to(
                device=cls_logits.device,
                dtype=cls_logits.dtype,
            ).reshape_as(cls_logits)

            cls_loss = nn.functional.binary_cross_entropy_with_logits(
                cls_logits,
                cls_target,
            )

        else:
            # CrossEntropyLoss expects integer class indices.
            cls_target = classification_target.to(
                device=cls_logits.device,
                dtype=torch.long,
            ).reshape(-1)

            cls_loss = nn.functional.cross_entropy(
                cls_logits,
                cls_target,
            )

        # Differentiable zero for the unused segmentation task
        seg_loss = cls_loss * 0.0

        return LossOutput(
            loss=cls_loss + seg_loss,
            loss_dict={
                "seg_loss": seg_loss,
                "cls_loss": cls_loss,
            },
        )
