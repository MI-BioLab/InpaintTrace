from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_, DropPath

from train.loss.focal_dice_loss import FocalDiceLoss


class ConvNeXtV2HugeModel(BenchmarkModel):

    def __init__(self, checkpoint_path, input_size=(512, 512)):
        super().__init__()

        self.input_size = input_size

        self.encoder = ConvNeXtV2(depths=[3, 3, 27, 3], dims=[352, 704, 1408, 2816])

        weights = torch.load(checkpoint_path, map_location="cpu")

        msg = self.encoder.load_state_dict(weights["model"], strict=False)

        print("Missing keys:")
        for k in msg.missing_keys:
            print(k)

        print("\nUnexpected keys:")
        for k in msg.unexpected_keys:
            print(k)

        self.encoder.requires_grad_(False)

        self.seg_head = FPNDecoder(
            channels=[352, 704, 1408, 2816],
            decoder_dim=512,
            out_channels=1,
        )

        self.cls_head = MultiScaleClassificationHead(
            channels=[352, 704, 1408, 2816], num_classes=1
        )

    def preprocess(self, batch):

        x = F.interpolate(
            batch,
            size=self.input_size,
            mode="bilinear",
            align_corners=False,
        )

        mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=x.device,
            dtype=x.dtype,
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=x.device,
            dtype=x.dtype,
        ).view(1, 3, 1, 1)

        x = (x - mean) / std

        context = {
            "height": batch.shape[2],
            "width": batch.shape[3],
        }
        return x, context

    def backbone(self, x):
        with torch.no_grad():
            features = self.encoder.forward_features(x)

        seg_logits = self.seg_head(features)
        cls_logits = self.cls_head(features)

        return (seg_logits, cls_logits)

    def postprocess(
        self,
        logits,
        context,
    ):

        seg_logits, cls_logits = logits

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


##########################################################################################################################################


class MultiScaleClassificationHead(nn.Module):

    def __init__(self, channels, embed_dim=256, hidden=512, num_classes=2):
        super().__init__()

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(c, embed_dim), nn.GELU(), nn.LayerNorm(embed_dim)
                )
                for c in channels
            ]
        )

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * len(channels), hidden),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, features):

        pooled = []

        for feat, proj in zip(features, self.projections):

            x = F.adaptive_avg_pool2d(feat, 1).flatten(1)
            pooled.append(proj(x))

        x = torch.cat(pooled, dim=1)

        return self.classifier(x)


class FPNDecoder(nn.Module):

    def __init__(
        self,
        channels=[192, 384, 768, 1536],
        decoder_dim=256,
        out_channels=1,
    ):
        super().__init__()

        # lateral projections
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, decoder_dim, kernel_size=1) for c in channels]
        )

        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
                    nn.BatchNorm2d(decoder_dim),
                    nn.ReLU(inplace=True),
                )
                for _ in channels
            ]
        )

        self.head = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim, out_channels, kernel_size=1),
        )

    def forward(self, features):

        # project channels
        feats = [lateral(f) for lateral, f in zip(self.lateral, features)]

        # top-down FPN fusion
        x = feats[-1]

        for i in range(len(feats) - 2, -1, -1):

            x = F.interpolate(
                x, size=feats[i].shape[-2:], mode="bilinear", align_corners=False
            )

            x = x + feats[i]

            x = self.smooth[i](x)

        # now x has resolution of stage0
        x = self.head(x)

        # ConvNeXt stride is 4, so recover input size
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)

        return x


class ConvNeXtV2(nn.Module):
    """ConvNeXt V2

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """

    def __init__(
        self,
        in_chans=3,
        num_classes=1000,
        depths=[3, 3, 9, 3],
        dims=[96, 192, 384, 768],
        drop_path_rate=0.0,
        head_init_scale=1.0,
    ):
        super().__init__()
        self.depths = depths
        self.downsample_layers = (
            nn.ModuleList()
        )  # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = (
            nn.ModuleList()
        )  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    Block(dim=dims[i], drop_path=dp_rates[cur + j])
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # final norm layer
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        # Adapted for segmentation features
        features = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            features.append(x)
        return features

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


class Block(nn.Module):
    """ConvNeXtV2 Block.

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
    """

    def __init__(self, dim, drop_path=0.0):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=7, padding=3, groups=dim
        )  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(
            dim, 4 * dim
        )  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class LayerNorm(nn.Module):
    """LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class GRN(nn.Module):
    """GRN (Global Response Normalization) layer"""

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x
