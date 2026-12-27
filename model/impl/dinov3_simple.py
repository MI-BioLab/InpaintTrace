import torch
import torch.nn as nn
import torch.nn.functional as F

from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
from train.loss.focal_dice_loss import FocalDiceLoss


class DINOv3SegmentationLinearHead(BenchmarkModel):

    def __init__(
        self,
        model_name: str,
        repo_name: str,
        checkpoint_path: str,
        num_classes: int = 2,
    ):
        super().__init__()

        self.encoder = torch.hub.load(
            repo_name,
            model_name,
            source="local",
            weights=checkpoint_path,
        )

        self.encoder.eval()
        self.encoder.requires_grad_(False)

        # get embedding dimension
        with torch.no_grad():
            dummy = torch.zeros(
                1,
                3,
                256,
                256,
            )

            feats = self.encoder.get_intermediate_layers(
                dummy,
                n=4,
            )

            embed_dim = feats[-1].shape[-1]

            cls = self.encoder(dummy)

            cls_dim = cls.shape[-1]

        self.seg_head = nn.Sequential(
            nn.Conv2d(
                embed_dim * 4,
                256,
                kernel_size=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                256,
                1,
                kernel_size=1,
            ),
        )

        self.cls_head = nn.Linear(
            cls_dim,
            num_classes,
        )

    def tokens_to_map(self, x):

        # x: B,N,C

        B, N, C = x.shape

        H = W = int(N**0.5)

        assert H * W == N

        x = x.reshape(
            B,
            H,
            W,
            C,
        )

        x = x.permute(
            0,
            3,
            1,
            2,
        )

        return x

    def preprocess(self, batch):

        # no resizing required
        # DINO accepts arbitrary sizes divisible by patch size

        return batch, {"size": batch.shape[-2:]}

    def backbone(self, batch):

        with torch.no_grad():

            feats = self.encoder.get_intermediate_layers(
                batch,
                n=4,
            )

            cls_token = self.encoder(batch)

        maps = [self.tokens_to_map(x) for x in feats]

        # resize all feature maps to same spatial size

        target_size = maps[0].shape[-2:]

        maps = [
            F.interpolate(
                x,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            for x in maps
        ]

        seg_features = torch.cat(
            maps,
            dim=1,
        )

        seg_logits = self.seg_head(seg_features)

        cls_logits = self.cls_head(cls_token)

        return (
            seg_logits,
            cls_logits,
        )

    def postprocess(
        self,
        logtis,
        context,
    ):

        seg_logits, cls_logits = logtis

        seg_logits = F.interpolate(
            seg_logits,
            size=context["size"],
            mode="bilinear",
            align_corners=False,
        )

        return ModelOutput(
            segmentation_logits=seg_logits,
            segmentation_probabilities=torch.sigmoid(seg_logits),
            classification_logits=cls_logits,
            classification_probabilities=torch.softmax(cls_logits, dim=1)[:, 1],
        )

    def compute_loss(self, model_output, segmentation_target, classification_target):
        seg_loss_fn = FocalDiceLoss()
        seg_loss = seg_loss_fn(model_output.segmentation_logits, segmentation_target)
        cls_loss_fn = nn.CrossEntropyLoss()
        cls_loss = cls_loss_fn(
            model_output.classification_logits, classification_target.long()
        )
        return LossOutput(
            loss=seg_loss + cls_loss,
            loss_dict={"seg_loss": seg_loss, "cls_loss": cls_loss},
        )
