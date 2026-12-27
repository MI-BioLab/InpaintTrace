from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
import cv2

from train.loss.bce_dice_loss import BCEDiceLoss


class MVSSNetModel(BenchmarkModel):
    def __init__(self, checkpoint_path, input_size=(512, 512)):
        super().__init__()
        self.input_size = input_size
        self.model = get_mvss(sobel=True, n_input=3, constrain=True)

        checkpoint_state = torch.load(checkpoint_path, map_location="cpu")

        if not isinstance(checkpoint_state, dict):
            raise TypeError(
                f"Expected checkpoint to be a state dict, "
                f"got {type(checkpoint_state)}"
            )
        model_state = self.model.state_dict()
        missing_keys = set(model_state.keys()) - set(checkpoint_state.keys())
        unexpected_keys = set(checkpoint_state.keys()) - set(model_state.keys())
        if missing_keys:
            raise RuntimeError(
                "Checkpoint is missing model parameters:\n"
                + "\n".join(sorted(missing_keys))
            )

        if unexpected_keys:
            raise RuntimeError(
                "Checkpoint contains unexpected parameters:\n"
                + "\n".join(sorted(unexpected_keys))
            )

        self.model.load_state_dict(checkpoint_state, strict=True)

        # for name, module in self.model.named_modules():
        #    module.register_forward_hook(check_output(name))

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        self.gmp = nn.MaxPool2d(input_size)

        self.bce_loss = nn.BCEWithLogitsLoss()

        self.edge_generator = MVSSNetEdgeGenerator(kernel_size=15)

        self.loss_fn = BCEDiceLoss(bce_weight=0.3, dice_weight=0.7)

    def preprocess(self, batch):  # use this for train

        original_h, original_w = batch.shape[-2:]

        # RGB -> BGR
        batch = batch[:, [2, 1, 0], :, :]

        # resize while still float in [0,1]
        batch = F.interpolate(
            batch,
            size=self.input_size,
            mode="bilinear",
            align_corners=False,
        )

        batch = (batch - self.mean) / self.std

        return batch, (original_h, original_w)

    def backbone(self, batch):

        edges, seg_pred = self.model(batch)

        # print("edge:", edges.shape)
        # print("seg: ", seg.shape)

        return (edges, seg_pred)

    def postprocess(self, pred, context):
        h, w = context
        edge_pred, seg_pred = pred

        # The benchmark loss uses only segmentation. Expose edges without
        # autograd so DDP can detect parameters used only by the edge branch.
        edge_pred = edge_pred.detach()

        masks_logits = F.interpolate(
            seg_pred,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )

        classification_logits = self.gmp(torch.sigmoid(seg_pred)).flatten(1).squeeze(1)

        # print("cls logits: ", classification_logits)

        return ModelOutput(
            segmentation_logits=masks_logits,
            segmentation_probabilities=torch.sigmoid(masks_logits),
            # classification_logits=classification_logits,
            # classification_prediction=torch.sigmoid(classification_logits),
            extras={
                "seg_logits": seg_pred,
                "seg_predictions": torch.sigmoid(seg_pred),
                "edge_logits": edge_pred,
                "edge_predictions": torch.sigmoid(edge_pred),
            },
        )

    def compute_loss(self, model_output, segmentation_target, classification_target):

        # print("Seg target: ", segmentation_target.shape)

        seg_target = F.interpolate(
            segmentation_target.float(),
            size=self.input_size,
            mode="nearest",
        )

        loss = self.loss_fn(model_output.extras["seg_logits"], seg_target)
        return LossOutput(loss=loss)
        """
        seg_target = (seg_target > 0.5).float()

        edge_target = self.edge_generator(seg_target)

        # print("Edge target: ", edge_target.shape)
        # print("edge pred:", model_output.extras["edge_predictions"].shape[-2:])

        # Model edge prediction is 128 x 128, so resize
        # the generated edge target to 128 x 128.
        edge_target = F.interpolate(
            edge_target,
            size=model_output.extras["edge_predictions"].shape[-2:],
            mode="nearest",
        )

        # print("Edge target: ", edge_target.shape)

        # Pixel-scale / segmentation loss
        seg_loss = dice_loss(
            model_output.extras["seg_predictions"],
            seg_target,
        )

        # Edge loss
        edge_loss = dice_loss(
            model_output.extras["edge_predictions"],
            edge_target,
        )

        # Image-scale classification loss
        classification_loss = self.bce_loss(
            model_output.classification_logits,
            classification_target.float(),
        )

        # MVSS-Net weighting
        lambda_seg = 0.16
        lambda_clf = 0.04
        lambda_edge = 1.0 - lambda_seg - lambda_clf  # 0.80

        weighted_seg = lambda_seg * seg_loss
        weighted_edge = lambda_edge * edge_loss
        weighted_clf = lambda_clf * classification_loss

        total_loss = weighted_seg + weighted_clf + weighted_edge

        #print("total loss: ", total_loss, weighted_seg, weighted_edge, weighted_clf)

        return LossOutput(
            loss=total_loss,
            loss_dict={
                "loss_seg": weighted_seg.detach(),
                "loss_edge": weighted_edge.detach(),
                "loss_clf": weighted_clf.detach(),
                "loss_seg_raw": seg_loss.detach(),
                "loss_edge_raw": edge_loss.detach(),
                "loss_clf_raw": classification_loss.detach(),
            },
        )
        """

    def preprocess_2(self, batch):  # use this for eval

        processed = []

        # benchmark tensor -> numpy
        batch = batch.detach().cpu().numpy()

        for img in batch:

            img = (img * 255.0).round().astype(np.uint8)

            original_h, original_w = img.shape[-2], img.shape[-1]

            # original fake_ was HWC.
            # benchmark tensor is CHW, so restore it.
            img = np.transpose(img, (1, 2, 0))

            # RGB -> BGR (to match cv2.imread pipeline)
            img = img[:, :, ::-1]

            img = cv2.resize(img, (self.input_size[1], self.input_size[0]))

            # this is exactly what direct_val() did
            img = np.transpose(img, (2, 0, 1))

            img = torch.from_numpy(img).float() / 255.0

            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)

            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

            img = (img - mean) / std

            processed.append(img)

        batch = torch.stack(processed, dim=0)

        batch = batch.to(next(self.model.parameters()).device)

        return batch, (original_h, original_w)

    """
    #old version
    def postprocess(self, pred, context):

        seg = torch.sigmoid(pred)

        masks = []

        for i in range(seg.shape[0]):
            mask = seg[i]

            # remove channel dimension
            if mask.ndim == 3:
                mask = mask.squeeze(0)

            # tensor -> PIL -> numpy
            mask = np.array(transforms.ToPILImage()(mask))
            h, w = context

            mask = cv2.resize(mask, (w, h))

            # numpy -> tensor
            mask = torch.from_numpy(mask).float() / 255.0
            mask = mask.unsqueeze(0)  # (1, H, W)
            mask = mask.to(pred.device)
            masks.append(mask)

        return ModelOutput(
            segmentation_logits=torch.stack([m for m in masks]),
        )
    """


def dice_loss(out, gt, smooth=1.0):
    gt = gt.view(-1)
    out = out.view(-1)

    intersection = (gt * out).sum()
    dice = (2.0 * intersection + smooth) / (
        torch.square(gt).sum() + torch.square(out).sum() + smooth
    )

    return 1.0 - dice


def check_output(name):
    def hook(module, inputs, output):
        outputs = output if isinstance(output, (tuple, list)) else [output]

        for i, out in enumerate(outputs):
            if torch.is_tensor(out) and not torch.isfinite(out).all():
                print(f"NON-FINITE OUTPUT: {name} [{i}]")
                print("shape:", out.shape)
                print("nan:", torch.isnan(out).any().item())
                print("inf:", torch.isinf(out).any().item())
                break

    return hook


###########################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
import numpy as np


class MVSSNetEdgeGenerator(nn.Module):
    def __init__(self, kernel_size=15):
        super().__init__()

        assert kernel_size % 2 == 1

        kernel = torch.zeros(1, 1, kernel_size, kernel_size)

        center = kernel_size // 2
        kernel[:, :, center, :] = 1
        kernel[:, :, :, center] = 1

        self.register_buffer("kernel", kernel)

    def _dilate(self, image):
        result = F.conv2d(
            image,
            self.kernel,
            stride=1,
            padding=self.kernel.shape[-1] // 2,
        )
        return (result > 0).float()

    def forward(self, mask):
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

        mask = mask.float()

        dilated = self._dilate(mask)
        inverse_dilated = self._dilate(1.0 - mask)

        edge = 1.0 - torch.abs(inverse_dilated - dilated)
        edge = (edge > 0).float()

        return edge


def get_mvss(
    backbone="resnet50",
    pretrained_base=True,
    nclass=1,
    sobel=True,
    n_input=3,
    constrain=True,
    **kwargs,
):
    model = MVSSNet(
        nclass,
        backbone=backbone,
        pretrained_base=pretrained_base,
        sobel=sobel,
        n_input=n_input,
        constrain=constrain,
        **kwargs,
    )
    return model


def get_sobel(in_chan, out_chan):
    filter_x = np.array(
        [
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ]
    ).astype(np.float32)
    filter_y = np.array(
        [
            [1, 2, 1],
            [0, 0, 0],
            [-1, -2, -1],
        ]
    ).astype(np.float32)

    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x)
    filter_y = torch.from_numpy(filter_y)
    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)
    conv_x = nn.Conv2d(
        in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False
    )
    conv_x.weight = filter_x
    conv_y = nn.Conv2d(
        in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False
    )
    conv_y.weight = filter_y
    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
    return sobel_x, sobel_y


def run_sobel(conv_x, conv_y, input):
    g_x = conv_x(input)
    g_y = conv_y(input)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2) + +1e-6)
    return torch.sigmoid(g) * input


def rgb2gray(rgb):
    b, g, r = rgb[:, 0, :, :], rgb[:, 1, :, :], rgb[:, 2, :, :]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    gray = torch.unsqueeze(gray, 1)
    return gray


class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.minus1 = torch.ones(self.in_channels, self.out_channels, 1) * -1.000

        super(BayarConv2d, self).__init__()
        # only (kernel_size ** 2 - 1) trainable params as the center element is always -1
        self.kernel = nn.Parameter(
            torch.rand(self.in_channels, self.out_channels, kernel_size**2 - 1),
            requires_grad=True,
        )

    def bayarConstraint(self):
        self.kernel.data = self.kernel.permute(2, 0, 1)
        self.kernel.data = torch.div(self.kernel.data, self.kernel.data.sum(0))
        self.kernel.data = self.kernel.permute(1, 2, 0)
        ctr = self.kernel_size**2 // 2
        real_kernel = torch.cat(
            (
                self.kernel[:, :, :ctr],
                self.minus1.to(self.kernel.device),
                self.kernel[:, :, ctr:],
            ),
            dim=2,
        )
        real_kernel = real_kernel.reshape(
            (self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
        )
        return real_kernel

    def forward(self, x):
        x = F.conv2d(
            x, self.bayarConstraint(), stride=self.stride, padding=self.padding
        )
        return x


model_urls = {
    "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
    "resnet101": "https://download.pytorch.org/models/resnet101-5d3b4d8f.pth",
}


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, rate=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=rate,
            dilation=rate,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, planes * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000, n_input=3):
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(
            n_input, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        rates = [1, 2, 4]
        self.layer4 = self._make_deeplabv3_layer(
            block, 512, layers[3], rates=rates, stride=1
        )  # stride 2 => stride 1
        self.avgpool = nn.AvgPool2d(7, stride=1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _make_deeplabv3_layer(self, block, planes, blocks, rates, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes, rate=rates[i]))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


def resnet(
    pretrained=False, layers=[3, 4, 6, 3], backbone="resnet50", n_input=3, **kwargs
):
    """Constructs a ResNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, layers, n_input=n_input, **kwargs)

    pretrain_dict = model_zoo.load_url(model_urls[backbone])
    try:
        model.load_state_dict(pretrain_dict, strict=False)
    except:
        print("loss conv1")
        model_dict = {}
        for k, v in pretrain_dict.items():
            if k in pretrain_dict and "conv1" not in k:
                model_dict[k] = v
        model.load_state_dict(model_dict, strict=False)
    print("load pretrain success")
    return model


class ResNet50(nn.Module):
    def __init__(self, pretrained=True, n_input=3):
        """Declare all needed layers."""
        super(ResNet50, self).__init__()
        self.model = resnet(
            n_input=n_input,
            pretrained=pretrained,
            layers=[3, 4, 6, 3],
            backbone="resnet50",
        )
        self.relu = self.model.relu  # Place a hook

        layers_cfg = [4, 5, 6, 7]
        self.blocks = []
        for i, num_this_layer in enumerate(layers_cfg):
            self.blocks.append(list(self.model.children())[num_this_layer])

    def base_forward(self, x):
        feature_map = []
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        for i, block in enumerate(self.blocks):
            x = block(x)
            feature_map.append(x)

        out = nn.AvgPool2d(x.shape[2:])(x).view(x.shape[0], -1)

        return feature_map, out


class ERB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ERB, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1
        )

    def forward(self, x, relu=True):
        x = self.conv1(x)
        res = self.conv2(x)
        res = self.bn(res)
        res = self.relu(res)
        res = self.conv3(res)
        if relu:
            return self.relu(x + res)
        else:
            return x + res


class MVSSNet(ResNet50):
    def __init__(
        self, nclass, aux=False, sobel=False, constrain=False, n_input=3, **kwargs
    ):
        super(MVSSNet, self).__init__(pretrained=True, n_input=n_input)
        self.num_class = nclass
        self.aux = aux

        self.__setattr__("exclusive", ["head"])

        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.upsample_4 = nn.Upsample(
            scale_factor=4, mode="bilinear", align_corners=True
        )
        self.sobel = sobel
        self.constrain = constrain

        self.erb_db_1 = ERB(256, self.num_class)
        self.erb_db_2 = ERB(512, self.num_class)
        self.erb_db_3 = ERB(1024, self.num_class)
        self.erb_db_4 = ERB(2048, self.num_class)

        self.erb_trans_1 = ERB(self.num_class, self.num_class)
        self.erb_trans_2 = ERB(self.num_class, self.num_class)
        self.erb_trans_3 = ERB(self.num_class, self.num_class)

        if self.sobel:
            print("----------use sobel-------------")
            self.sobel_x1, self.sobel_y1 = get_sobel(256, 1)
            self.sobel_x2, self.sobel_y2 = get_sobel(512, 1)
            self.sobel_x3, self.sobel_y3 = get_sobel(1024, 1)
            self.sobel_x4, self.sobel_y4 = get_sobel(2048, 1)

        if self.constrain:
            print("----------use constrain-------------")
            self.noise_extractor = ResNet50(n_input=3, pretrained=True)
            self.constrain_conv = BayarConv2d(in_channels=1, out_channels=3, padding=2)
            self.head = _DAHead(2048 + 2048, self.num_class, aux, **kwargs)
        else:
            self.head = _DAHead(2048, self.num_class, aux, **kwargs)

    def forward(self, x):
        size = x.size()[2:]
        input_ = x.clone()
        feature_map, _ = self.base_forward(input_)
        c1, c2, c3, c4 = feature_map

        if self.sobel:
            res1 = self.erb_db_1(run_sobel(self.sobel_x1, self.sobel_y1, c1))
            res1 = self.erb_trans_1(
                res1
                + self.upsample(
                    self.erb_db_2(run_sobel(self.sobel_x2, self.sobel_y2, c2))
                )
            )
            res1 = self.erb_trans_2(
                res1
                + self.upsample_4(
                    self.erb_db_3(run_sobel(self.sobel_x3, self.sobel_y3, c3))
                )
            )
            res1 = self.erb_trans_3(
                res1
                + self.upsample_4(
                    self.erb_db_4(run_sobel(self.sobel_x4, self.sobel_y4, c4))
                ),
                relu=False,
            )

        else:
            res1 = self.erb_db_1(c1)
            res1 = self.erb_trans_1(res1 + self.upsample(self.erb_db_2(c2)))
            res1 = self.erb_trans_2(res1 + self.upsample_4(self.erb_db_3(c3)))
            res1 = self.erb_trans_3(
                res1 + self.upsample_4(self.erb_db_4(c4)), relu=False
            )

        if self.constrain:
            x = rgb2gray(x)
            x = self.constrain_conv(x)
            constrain_features, _ = self.noise_extractor.base_forward(x)
            constrain_feature = constrain_features[-1]
            c4 = torch.cat([c4, constrain_feature], dim=1)

        outputs = []

        x = self.head(c4)
        x0 = F.interpolate(x[0], size, mode="bilinear", align_corners=True)
        outputs.append(x0)

        if self.aux:
            x1 = F.interpolate(x[1], size, mode="bilinear", align_corners=True)
            x2 = F.interpolate(x[2], size, mode="bilinear", align_corners=True)
            outputs.append(x1)
            outputs.append(x2)

        return res1, x0


class _PositionAttentionModule(nn.Module):
    """Position attention module"""

    def __init__(self, in_channels, **kwargs):
        super(_PositionAttentionModule, self).__init__()
        self.conv_b = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_c = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_d = nn.Conv2d(in_channels, in_channels, 1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        feat_b = self.conv_b(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        feat_c = self.conv_c(x).view(batch_size, -1, height * width)
        attention_s = self.softmax(torch.bmm(feat_b, feat_c))
        feat_d = self.conv_d(x).view(batch_size, -1, height * width)
        feat_e = torch.bmm(feat_d, attention_s.permute(0, 2, 1)).view(
            batch_size, -1, height, width
        )
        out = self.alpha * feat_e + x

        return out


class _ChannelAttentionModule(nn.Module):
    """Channel attention module"""

    def __init__(self, **kwargs):
        super(_ChannelAttentionModule, self).__init__()
        self.beta = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        feat_a = x.view(batch_size, -1, height * width)
        feat_a_transpose = x.view(batch_size, -1, height * width).permute(0, 2, 1)
        attention = torch.bmm(feat_a, feat_a_transpose)
        attention_new = (
            torch.max(attention, dim=-1, keepdim=True)[0].expand_as(attention)
            - attention
        )
        attention = self.softmax(attention_new)

        feat_e = torch.bmm(attention, feat_a).view(batch_size, -1, height, width)
        out = self.beta * feat_e + x

        return out


class _DAHead(nn.Module):
    def __init__(
        self,
        in_channels,
        nclass,
        aux=True,
        norm_layer=nn.BatchNorm2d,
        norm_kwargs=None,
        **kwargs,
    ):
        super(_DAHead, self).__init__()
        self.aux = aux
        inter_channels = in_channels // 4
        self.conv_p1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True),
        )
        self.conv_c1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True),
        )
        self.pam = _PositionAttentionModule(inter_channels, **kwargs)
        self.cam = _ChannelAttentionModule(**kwargs)
        self.conv_p2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True),
        )
        self.conv_c2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True),
        )
        self.out = nn.Sequential(nn.Dropout(0.1), nn.Conv2d(inter_channels, nclass, 1))
        if aux:
            self.conv_p3 = nn.Sequential(
                nn.Dropout(0.1), nn.Conv2d(inter_channels, nclass, 1)
            )
            self.conv_c3 = nn.Sequential(
                nn.Dropout(0.1), nn.Conv2d(inter_channels, nclass, 1)
            )

    def forward(self, x):
        feat_p = self.conv_p1(x)
        feat_p = self.pam(feat_p)
        feat_p = self.conv_p2(feat_p)

        feat_c = self.conv_c1(x)
        feat_c = self.cam(feat_c)
        feat_c = self.conv_c2(feat_c)

        feat_fusion = feat_p + feat_c

        outputs = []
        fusion_out = self.out(feat_fusion)
        outputs.append(fusion_out)
        if self.aux:
            p_out = self.conv_p3(feat_p)
            c_out = self.conv_c3(feat_c)
            outputs.append(p_out)
            outputs.append(c_out)

        return tuple(outputs)
