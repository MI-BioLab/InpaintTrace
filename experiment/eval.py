"""Evaluate one detector on the InpaintTrace test split."""

from pathlib import Path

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
    TrainingConfig,
    TrainDataLoaderConfig,
)
from data.collate_policy import StackCollate
from experiment._presets import DATASET, MODELS, RESULTS, model_parser
from window.timeline import TIMELINE


def build_config(
    model: str,
    *,
    dataset: Path = DATASET,
    weights: Path | None = None,
    checkpoint: Path | None = None,
    results: Path = RESULTS,
    accelerator: str = "cuda",
) -> ExperimentConfig:
    preset = MODELS[model]
    if preset.needs_trained_checkpoint and checkpoint is None:
        raise ValueError(
            f"{model} requires a trained InpaintTrace checkpoint (--checkpoint)."
        )
    if weights is not None and preset.weights is None:
        raise ValueError(f"{model} takes trained weights through --checkpoint.")

    return ExperimentConfig(
        experiment_name=f"eval_{model}",
        runtime=RuntimeConfig(
            accelerator=accelerator,
            devices=1,
            precision="bf16-mixed" if accelerator == "cuda" else "32-true",
        ),
        train_dataset=None,
        test_datasets=[DatasetConfig("test", str(dataset), list(TIMELINE))],
        execution=ExecutionConfig(
            skip_train=True,
            load_checkpoint_in_window=(
                [str(checkpoint)] if checkpoint is not None else []
            ),
        ),
        output=OutputConfig(result_folder=str(results)),
        train_dataloader=TrainDataLoaderConfig(
            batch_size=1,
            sample_multiplier=1,
            train_transform=ComponentConfig(IdentityPipeline),
            collate_policy=ComponentConfig(StackCollate),
        ),
        test_dataloader=TestDataLoaderConfig(pin_memory=accelerator == "cuda"),
        model=ModelConfig(
            model=preset.component(weights),
            optimizer=ComponentConfig(torch.optim.AdamW),
        ),
        training=TrainingConfig(epochs_per_window=1),
        verbosity={"info", "warning", "progress"},
    )


def evaluation_parser(description: str):
    parser = model_parser(description)
    parser.add_argument(
        "--checkpoint", type=Path, help="Trained InpaintTrace checkpoint."
    )
    parser.add_argument("--accelerator", choices=("cuda", "cpu"), default="cuda")
    return parser


def config_from_args() -> ExperimentConfig:
    parser = evaluation_parser(__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    try:
        return build_config(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    from main import main

    main(config_from_args())
