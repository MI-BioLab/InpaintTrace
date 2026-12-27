"""Run a one-window CPU example with a generated dataset."""

from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Image as DatasetImage, Value
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from augmentation.pipeline.identity_pipeline import IdentityPipeline
from config.component_config import ComponentConfig
from config.experiment_config import (
    DatasetConfig,
    ExecutionConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    RuntimeConfig,
    TestDataLoaderConfig,
    TrainDataLoaderConfig,
    TrainingConfig,
)
from data.collate_policy import StackCollate
from model.benchmark_model import BenchmarkModel, LossOutput
from util.constants import TEST_SPLIT, TRAIN_SPLIT

DATASET_PATH = Path("results") / "example_dataset"
GENERATOR = "example_edit"


class ExampleDetector(BenchmarkModel):
    """Predict a single segmentation logit per pixel."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 1, kernel_size=1),
        )

    def backbone(self, batch):
        return self.net(batch)

    def compute_loss(self, model_output, segmentation_target, classification_target):
        loss = F.binary_cross_entropy_with_logits(
            model_output.segmentation_logits, segmentation_target.float()
        )
        return LossOutput(loss=loss)


cfg = ExperimentConfig(
    experiment_name="example_cpu",
    runtime=RuntimeConfig(accelerator="cpu", devices=1, precision="32-true"),
    train_dataset=DatasetConfig("training", str(DATASET_PATH), [GENERATOR]),
    test_datasets=[DatasetConfig("demo", str(DATASET_PATH), [GENERATOR])],
    execution=ExecutionConfig(),
    output=OutputConfig(save_masks_as_img=True, save_masks_mode="window"),
    train_dataloader=TrainDataLoaderConfig(
        batch_size=2,
        sample_multiplier=1,
        train_transform=ComponentConfig(IdentityPipeline),
        collate_policy=ComponentConfig(StackCollate),
        shuffle=True,
        class_balancing=False,
    ),
    test_dataloader=TestDataLoaderConfig(class_balancing=False),
    model=ModelConfig(
        model=ComponentConfig(ExampleDetector),
        optimizer=ComponentConfig(torch.optim.AdamW, {"lr": 1e-3}),
    ),
    training=TrainingConfig(epochs_per_window=1),
)


def make_split(name: str, count: int, offset: int) -> Dataset:
    """Create equally sized images with and without a marked region."""
    rows = []
    for index in range(count):
        label = index % 2
        image = Image.new("RGB", (32, 32), (30 + index * 3, 50, 70))
        mask = Image.new("L", image.size)
        if label:
            left = offset + index
            box = (left, 8, left + 9, 17)
            ImageDraw.Draw(image).rectangle(box, fill=(210, 170, 95))
            ImageDraw.Draw(mask).rectangle(box, fill=255)
        rows.append(
            {
                "image": image,
                "mask": mask,
                "label": label,
                "generator": GENERATOR if label else "",
                "origin_dataset": "example",
                "image_id": f"{name}_{index:02d}",
            }
        )
    features = Features(
        {
            "image": DatasetImage(),
            "mask": DatasetImage(),
            "label": Value("int64"),
            "generator": Value("string"),
            "origin_dataset": Value("string"),
            "image_id": Value("string"),
        }
    )
    return Dataset.from_list(rows, features=features)


def prepare_example_dataset(path: Path) -> None:
    if (path / "dataset_dict.json").is_file():
        return
    if path.exists():
        raise FileExistsError(f"Example dataset directory already exists: {path}")
    DatasetDict(
        {
            TRAIN_SPLIT: make_split(TRAIN_SPLIT, count=8, offset=3),
            TEST_SPLIT: make_split(TEST_SPLIT, count=4, offset=12),
        }
    ).save_to_disk(str(path))


if __name__ == "__main__":
    from main import main

    prepare_example_dataset(DATASET_PATH)
    main(cfg)
