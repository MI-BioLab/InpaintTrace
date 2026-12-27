from pathlib import Path

import torch
from lightning import Fabric
from lightning.fabric.utilities.seed import seed_everything

from config.experiment_config import ExperimentConfig
from data.inpainting_dataset import InpaintingDataset
from data.setup_data import setup_test_dataloader
from logger.log_record import LogRecord
from train.trainer import Trainer
from util.constants import (
    CLASSIFICATION_DEFAULT_PATH,
    EVALUATION_DEFAULT_PATH,
    IMAGE_DEFAULT_PATH,
    TEST_SEED,
)
from util.utils import flog


class EvaluationRunner:
    """Run scheduled datasets sequentially with one trainer and separate outputs."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        fabric: Fabric,
        datasets: dict[str, InpaintingDataset],
        schedules: dict[str, list[dict]],
    ) -> None:
        self.cfg = cfg
        self.fabric = fabric
        self.datasets = datasets
        self.schedules = schedules
        self.seed = TEST_SEED + fabric.global_rank
        self.run_dir = Path(cfg.output.result_folder) / cfg.experiment_name
        self.loaders = {}

    def prepare_window(self, window_index: int) -> None:
        """Prepare the evaluation loaders for this run window."""
        self.loaders.clear()
        for name, schedule in self.schedules.items():
            if window_index >= len(schedule):
                continue
            window = schedule[window_index]
            dataset = self.datasets[name]
            flog(
                self.cfg,
                self.fabric,
                "info",
                f"Preparing evaluation dataset {name} for window {window['index']}",
            )
            self.loaders[name] = setup_test_dataloader(
                self.cfg,
                dataset,
                window,
                self.fabric,
                name=name,
                worker_generator=torch.Generator().manual_seed(self.seed),
            )

    def evaluate(
        self, trainer: Trainer, window_index: int, epoch: int | None, *, export: bool
    ) -> list[LogRecord]:
        """Evaluate active datasets and return records once all passes succeed."""
        records = []
        output = self.cfg.output
        for name, loader in self.loaders.items():
            seed_everything(self.seed, verbose=False)
            self.datasets[name].reset_evaluation_seed(self.seed)
            loader.generator.manual_seed(self.seed)
            root = self.run_dir / EVALUATION_DEFAULT_PATH / name

            save_masks = export and (
                output.save_masks_mode == "window"
                or (
                    output.save_masks_mode == "end"
                    and window_index == len(self.schedules[name]) - 1
                )
            )
            stats = trainer.evaluate(
                loader,
                save_image_predictions=save_masks and output.save_masks_as_img,
                save_numpy_predictions=save_masks and output.save_masks_as_np,
                classification_save_dir=(
                    root
                    / CLASSIFICATION_DEFAULT_PATH
                    / str(window_index)
                    / f"window_{window_index:03d}.csv"
                    if export and output.save_classification_predictions
                    else None
                ),
                image_save_dir=(
                    root / IMAGE_DEFAULT_PATH / f"{window_index:03d}"
                    if export
                    else None
                ),
                report_sample_counts=True,
            )
            flog(self.cfg, self.fabric, "info", f"Evaluation data ({name}): {stats}")
            step = window_index
            if epoch is not None:
                step = window_index * self.cfg.training.epochs_per_window + epoch
            records.append(
                LogRecord(
                    split="eval",
                    window=window_index,
                    epoch=epoch,
                    step=step,
                    metrics=stats,
                    evaluation_dataset=name,
                    evaluation_window=window_index,
                )
            )
        return records
