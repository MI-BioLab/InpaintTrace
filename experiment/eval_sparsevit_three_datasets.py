import torch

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
from model.impl.sparsevit import SparseViTModel
from window.strategy.all_generators import AllGenerators
from window.timeline import TIMELINE

MINI_PATH = "dataset/hf_dataset_mini"


def keep_inpaint_and_real(sample):
    """Keep local inpainting edits and the unedited controls."""
    return sample["inpaint_type"] in {"inpaint", ""}


cfg = ExperimentConfig(
    experiment_name="eval_sparsevit_three_datasets_trained_noaug_V3",
    runtime=RuntimeConfig(accelerator="cuda", devices=1, precision="16-mixed"),
    train_dataset=None,
    test_datasets=[
        DatasetConfig(
            name="mini_inpaint",
            dataset_path=MINI_PATH,
            timeline=TIMELINE.copy(),
            window_strategy=ComponentConfig(AllGenerators),
            selector=keep_inpaint_and_real,
        ),
        DatasetConfig(
            name="coverage",
            dataset_path="dataset/hf_dataset_coverage",
            timeline=["COVERAGE"],
            window_strategy=ComponentConfig(AllGenerators),
        ),
        DatasetConfig(
            name="mini_all",
            dataset_path=MINI_PATH,
            timeline=TIMELINE.copy(),
            window_strategy=ComponentConfig(AllGenerators),
        ),
    ],
    execution=ExecutionConfig(
        skip_train=True,
        load_checkpoint_in_window=[
            r"D:\Workspace\benchmark_results\final_data\train_sparsevit_final_20260918\checkpoints\005\checkpoint.ckpt"
        ],
    ),
    output=OutputConfig(
        save_masks_as_img=False,
        save_masks_mode="window",
    ),
    train_dataloader=TrainDataLoaderConfig(
        batch_size=1,
        sample_multiplier=1,
        train_transform=ComponentConfig(IdentityPipeline),
        collate_policy=ComponentConfig(StackCollate),
    ),
    test_dataloader=TestDataLoaderConfig(pin_memory=True, class_balancing=False),
    model=ModelConfig(
        model=ComponentConfig(
            SparseViTModel,
            {"checkpoint_path": "model_checkpoint/sparsevit/sparsevit.pth"},
        ),
        optimizer=ComponentConfig(torch.optim.AdamW),
    ),
    training=TrainingConfig(epochs_per_window=1),
    verbosity={"info", "warning", "progress"},
)


if __name__ == "__main__":
    from main import main

    main(cfg)
