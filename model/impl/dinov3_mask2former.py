import torch
import torch.nn as nn
import torch.nn.functional as F


from dinov3_repo.dinov3.eval.segmentation.models.backbone.dinov3_adapter import (
    DINOv3_Adapter,
)
from dinov3_repo.dinov3.eval.segmentation.models.heads.mask2former_head import (
    Mask2FormerHead,
)
from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
from train.loss.focal_dice_loss import FocalDiceLoss


class DINOv3Mask2FormerModel(BenchmarkModel):

    def __init__(
        self,
        model_name: str,
        repo_name: str,
        checkpoint_path: str,
        num_classes_cls=2,
        input_size=(256, 256),
    ):
        super().__init__()

        self.input_size = input_size

        encoder = torch.hub.load(
            repo_name,
            model_name,
            source="local",
            weights=checkpoint_path,
        )
        encoder.requires_grad_(False)

        num_blocks = len(encoder.blocks)
        interaction_indexes = [
            num_blocks // 4 - 1,
            num_blocks // 2 - 1,
            (3 * num_blocks) // 4 - 1,
            num_blocks - 1,
        ]

        self.adapter = DINOv3_Adapter(
            encoder,
            interaction_indexes=interaction_indexes,
            pretrain_size=512,
        )

        self.seg_head = Mask2FormerHead(
            input_shape=self._build_input_shape(input_size=input_size),
            num_classes=1,
            hidden_dim=1024,
        )

        self.cls_head = nn.Linear(
            self.adapter.backbone.embed_dim,
            num_classes_cls,
        )

    def train(self, mode=True):
        super().train(mode)
        self.adapter.backbone.eval()
        return self

    def _build_input_shape(self, input_size):

        dummy = torch.zeros(
            1,
            3,
            *input_size,
            device=next(self.adapter.backbone.parameters()).device,
        )

        with torch.no_grad():
            features = self.adapter(dummy)

        shapes = {}

        strides = {
            "1": 4,
            "2": 8,
            "3": 16,
            "4": 32,
        }

        for key, value in features.items():
            _, C, H, W = value.shape

            shapes[key] = (
                C,
                H,
                W,
                strides[key],
            )

        return shapes

    def preprocess(self, batch):

        x = F.interpolate(
            batch,
            size=self.input_size,
            mode="bilinear",
            align_corners=False,
        )
        context = {
            "height": batch.shape[2],
            "width": batch.shape[3],
        }
        return x, context

    def backbone(self, batch):
        with torch.no_grad():
            cls_token = self.adapter.backbone(batch)

        features = self.adapter(batch)

        seg_output = self.seg_head(features)

        # pred_logits = seg_output["pred_logits"]
        # scores = (
        #    pred_logits[..., :-1]
        #    .softmax(-1)
        #    .squeeze(-1)
        # )
        masks = seg_output["pred_masks"]
        seg_logits = masks.mean(dim=1)
        seg_logits = seg_logits.unsqueeze(1)

        cls_logits = self.cls_head(cls_token)

        return seg_logits, cls_logits

    def postprocess(
        self,
        pred,
        context,
    ):

        seg_logits, cls_logits = pred

        h = context["height"]
        w = context["width"]
        seg_logits = F.interpolate(
            seg_logits,
            size=(h, w),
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
        seg_loss_fn = FocalDiceLoss()
        seg_loss = seg_loss_fn(model_output.segmentation_logits, segmentation_target)
        cls_loss_fn = nn.BCEWithLogitsLoss()
        cls_loss = cls_loss_fn(
            model_output.classification_logits.squeeze(1), classification_target
        )
        return LossOutput(
            loss=seg_loss + cls_loss,
            loss_dict={"seg_loss": seg_loss, "cls_loss": cls_loss},
        )
