from pathlib import Path
import sys

import torch.nn as nn
import torch
import torch.nn.functional as F

from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
from train.loss.focal_dice_loss import FocalDiceLoss


class TruforModel(BenchmarkModel):

    def __init__(self, checkpoint_path, input_size=(512, 512)):
        super().__init__()

        self.input_size = input_size

        self.model = self.build_trufor_model(checkpoint_path)

        self.model.eval()

    def preprocess(self, batch):
        """
        batch = F.interpolate(
            batch,
            size=self.input_size,
            mode="bilinear",
            align_corners=False,
        )
        """

        context = {
            "height": batch.shape[2],
            "width": batch.shape[3],
        }
        return batch, context

    def backbone(self, x):
        pred, conf, det, npp = self.model.forward(x, save_np=False)
        # conf can be used but not in the original experiment
        return (pred, det)

    def postprocess(
        self,
        logits,
        context,
    ):

        seg_logits, cls_logits = logits

        # Convert 2-class logits into manipulated-class probability.
        seg_logits = F.softmax(seg_logits, dim=1)[:, 1:2]

        """
        h = context["height"]
        w = context["width"]
        seg_logits = F.interpolate(
            seg_logits,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        """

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

    def build_trufor_model(self, checkpoint_path):

        INPAINTBENCH_ROOT = Path(__file__).resolve().parents[2]

        TRUFOR_ROOT = INPAINTBENCH_ROOT / "trufor_repo" / "TruFor"
        TRUFOR_TRAIN_TEST = TRUFOR_ROOT / "TruFor_train_test"
        TRUFOR_CONFIG = TRUFOR_TRAIN_TEST / "lib" / "config" / "trufor_ph3.yaml"

        print("InpaintBench root:", INPAINTBENCH_ROOT)
        print("TruFor root:", TRUFOR_ROOT)
        print("TruFor_train_test:", TRUFOR_TRAIN_TEST)
        print("TruFor config:", TRUFOR_CONFIG)

        if not TRUFOR_CONFIG.exists():
            raise FileNotFoundError(f"TruFor config not found:\n{TRUFOR_CONFIG}")

        if str(TRUFOR_TRAIN_TEST) not in sys.path:
            sys.path.insert(0, str(TRUFOR_TRAIN_TEST))

        from lib.config.default import _C as config
        from lib.utils import get_model

        cfg = config.clone()
        cfg.defrost()

        cfg.merge_from_file(str(TRUFOR_CONFIG))

        cfg.TEST.MODEL_FILE = str(Path(checkpoint_path).resolve())

        cfg.freeze()

        checkpoint = torch.load(
            cfg.TEST.MODEL_FILE,
            map_location="cpu",
            weights_only=False,
        )

        model = get_model(cfg)
        model.load_state_dict(checkpoint["state_dict"])

        return model
