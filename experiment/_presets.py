"""Model and training defaults shared by the experiment entry points."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from config.component_config import ComponentConfig
from data.collate_policy import ResizeCollate, StackCollate
from model.benchmark_model import BenchmarkModel, LossOutput
from model.impl.convnext_huge import ConvNeXtV2HugeModel
from model.impl.dinov3_only_cls import DINOv3ClsLinearHead
from model.impl.dinov3_only_cls_aigenbench import DINOv3ClsAIGenBench
from model.impl.dinov3_simple import DINOv3SegmentationLinearHead
from model.impl.mesorch import MesorchModel
from model.impl.mesorch_p import MesorchPModel
from model.impl.mvssnet import MVSSNetModel
from model.impl.sparsevit import SparseViTModel
from model.impl.unet_seg_cls import UNetSegCls
from model.impl.unet_seg_model import UNetSegModel
from train.loss.bce_dice_loss import BCEDiceLoss
from window.strategy.all_generators import AllGenerators
from window.strategy.past_period import PastPeriod
from window.strategy.window_strategy import WindowStrategy

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "hf_dataset"
RESULTS = ROOT / "results"

_ONE_CYCLE = ComponentConfig(torch.optim.lr_scheduler.OneCycleLR, {"max_lr": 1e-3})
_COSINE = ComponentConfig(torch.optim.lr_scheduler.CosineAnnealingLR, {"eta_min": 1e-6})
_DINO_WEIGHTS = "dinov3/checkpoints/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
_DINO_ARGS = {"model_name": "dinov3_vitl16", "repo_name": str(ROOT / "dinov3_repo")}


class SparseViTBCEDiceModel(SparseViTModel):
    """Use the same training objective as Mesorch and MVSSNet."""

    accumulation_counts = None

    def __init__(self, checkpoint_path, target_size=(512, 512)):
        super().__init__(checkpoint_path, target_size)
        self.loss_fn = BCEDiceLoss(bce_weight=0.3, dice_weight=0.7)

    def compute_loss(self, model_output, segmentation_target, classification_target):
        target = self._resize_loss_target(segmentation_target)
        return LossOutput(loss=self.loss_fn(model_output.extras["seg_logits"], target))


@dataclass(frozen=True)
class ModelPreset:
    model: ComponentConfig
    weights: str | None = None
    needs_trained_checkpoint: bool = False
    train_model: type[BenchmarkModel] | None = None
    window_strategy: type[WindowStrategy] = PastPeriod
    evaluate_periods: bool = False
    epochs: int = 1
    batch_size: int = 32
    accumulation: int = 1
    resize: int = 512
    collate: type = StackCollate
    learning_rate: float = 3e-5
    scheduler: ComponentConfig | None = None

    def component(
        self, weights: Path | None, *, training: bool = False
    ) -> ComponentConfig:
        kwargs = dict(self.model.kwargs)
        if self.weights is not None:
            kwargs["checkpoint_path"] = str(
                weights or (ROOT / "model_checkpoint" / self.weights)
            )
        builder = (
            self.train_model if training and self.train_model else self.model.builder
        )
        return ComponentConfig(builder, kwargs)


MODELS = {
    "mesorch": ModelPreset(
        ComponentConfig(MesorchModel),
        "mesorch/mesorch-98.pth",
        evaluate_periods=True,
        epochs=8,
        batch_size=16,
        accumulation=2,
        scheduler=_COSINE,
    ),
    "mesorch_p": ModelPreset(
        ComponentConfig(MesorchPModel),
        "mesorch/mesorch_p-118.pth",
        evaluate_periods=True,
        epochs=8,
        scheduler=_COSINE,
    ),
    "mvssnet_casia": ModelPreset(
        ComponentConfig(MVSSNetModel),
        "mvssnet/mvssnet_casia.pt",
        evaluate_periods=True,
        epochs=8,
        scheduler=_COSINE,
    ),
    "mvssnet_defacto": ModelPreset(
        ComponentConfig(MVSSNetModel),
        "mvssnet/mvssnet_defacto.pt",
        evaluate_periods=True,
        epochs=8,
        scheduler=_COSINE,
    ),
    "sparsevit": ModelPreset(
        ComponentConfig(SparseViTModel),
        "sparsevit/sparsevit.pth",
        train_model=SparseViTBCEDiceModel,
        evaluate_periods=True,
        epochs=8,
        scheduler=_COSINE,
    ),
    "convnextv2_huge": ModelPreset(
        ComponentConfig(ConvNeXtV2HugeModel),
        "convnext-v2/checkpoints/convnextv2_huge_22k_512_ema.pt",
        needs_trained_checkpoint=True,
        scheduler=_ONE_CYCLE,
    ),
    "dinov3_seg": ModelPreset(
        ComponentConfig(DINOv3SegmentationLinearHead, _DINO_ARGS),
        _DINO_WEIGHTS,
        needs_trained_checkpoint=True,
        scheduler=_ONE_CYCLE,
    ),
    "dinov3_cls": ModelPreset(
        ComponentConfig(DINOv3ClsLinearHead, _DINO_ARGS),
        _DINO_WEIGHTS,
        needs_trained_checkpoint=True,
        learning_rate=5e-6,
        scheduler=ComponentConfig(
            torch.optim.lr_scheduler.OneCycleLR,
            {
                "max_lr": 1e-5,
                "pct_start": 0.3,
                "div_factor": 2.0,
                "final_div_factor": 5.0,
            },
        ),
    ),
    "dinov3_aigenbench": ModelPreset(
        ComponentConfig(DINOv3ClsAIGenBench, _DINO_ARGS),
        "dinov3/checkpoints/epoch=3-step=9500.ckpt",
        window_strategy=AllGenerators,
        epochs=10,
        batch_size=16,
        accumulation=4,
        resize=256,
        collate=ResizeCollate,
        learning_rate=2e-6,
    ),
    "unet": ModelPreset(
        ComponentConfig(UNetSegModel),
        needs_trained_checkpoint=True,
        scheduler=_ONE_CYCLE,
    ),
    "unet_cls": ModelPreset(
        ComponentConfig(UNetSegCls),
        needs_trained_checkpoint=True,
        scheduler=_ONE_CYCLE,
    ),
}


def model_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument(
        "--weights", type=Path, help="Override the model's native weights."
    )
    parser.add_argument(
        "--results", type=Path, default=RESULTS, help="Results directory."
    )
    return parser
