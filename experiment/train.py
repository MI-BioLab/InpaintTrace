"""Train one detector on the InpaintTrace benchmark."""

from pathlib import Path

import torch

from augmentation.pipeline.inpaint_augmentation_pipeline import (
    InpaintAugmentationPipeline,
)
from augmentation.transform.augmentation_transforms import (
    build_image_only_transform_1,
    build_image_only_transform_2,
    build_joint_resize,
    build_joint_transform_1,
    build_joint_transform_2,
)
from config.component_config import ComponentConfig
from config.experiment_config import (
    DatasetConfig,
    ExecutionConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    RuntimeConfig,
    SchedulerConfig,
    TestDataLoaderConfig,
    TrainingConfig,
    TrainDataLoaderConfig,
)
from experiment._presets import DATASET, MODELS, RESULTS, model_parser
from window.strategy.next_period import NextPeriod
from window.strategy.past_period import PastPeriod
from window.strategy.whole_period import WholePeriod
from window.timeline import TIMELINE


def build_config(
    model: str,
    *,
    dataset: Path = DATASET,
    weights: Path | None = None,
    checkpoint: Path | None = None,
    results: Path = RESULTS,
    devices: int = 1,
    batch_size: int | None = None,
    resume: bool = False,
) -> ExperimentConfig:
    preset = MODELS[model]
    if weights is not None and preset.weights is None:
        raise ValueError(f"{model} takes trained weights through --checkpoint.")
    if devices < 1 or (batch_size is not None and batch_size < 1):
        raise ValueError("Devices and batch size must be positive.")
    if resume and checkpoint is not None:
        raise ValueError("Choose either --resume or --checkpoint.")

    evaluations = (
        [
            ("past_period", PastPeriod),
            ("next_period", NextPeriod),
            ("whole_period", WholePeriod),
        ]
        if preset.evaluate_periods
        else [("test", preset.window_strategy)]
    )
    scheduler = preset.scheduler
    train_transform = ComponentConfig(
        InpaintAugmentationPipeline,
        {
            "image_only_transforms": [
                build_image_only_transform_1(),
                build_image_only_transform_2(),
            ],
            "joint_transforms": [
                build_joint_transform_1(),
                build_joint_transform_2(),
                build_joint_resize(preset.resize, preset.resize),
            ],
        },
    )
    return ExperimentConfig(
        experiment_name=f"train_{model}",
        runtime=RuntimeConfig(
            accelerator="cuda",
            devices=devices,
            strategy="ddp_find_unused_parameters_true" if devices > 1 else "auto",
            precision="16-mixed",
            float32_matmul_precision="high",
        ),
        train_dataset=DatasetConfig(
            "training",
            str(dataset),
            list(TIMELINE),
            ComponentConfig(preset.window_strategy),
        ),
        test_datasets=[
            DatasetConfig(name, str(dataset), list(TIMELINE), ComponentConfig(strategy))
            for name, strategy in evaluations
        ],
        execution=ExecutionConfig(
            skip_train=False,
            reuse_model_weights=True,
            restart_from_last_completed_checkpoint=resume,
            load_checkpoint_in_window=(
                [str(checkpoint)] if checkpoint is not None else []
            ),
        ),
        output=OutputConfig(
            result_folder=str(results), save_masks_as_img=True, save_masks_mode="window"
        ),
        train_dataloader=TrainDataLoaderConfig(
            batch_size=batch_size if batch_size is not None else preset.batch_size,
            sample_multiplier=4,
            train_transform=train_transform,
            collate_policy=ComponentConfig(preset.collate),
            pin_memory=True,
        ),
        test_dataloader=TestDataLoaderConfig(),
        model=ModelConfig(
            model=preset.component(weights, training=True),
            optimizer=ComponentConfig(
                torch.optim.AdamW,
                {"lr": preset.learning_rate, "weight_decay": 1e-4},
            ),
            scheduler=(
                SchedulerConfig(
                    ComponentConfig(scheduler.builder, dict(scheduler.kwargs)),
                    step_on="optimizer_step",
                )
                if scheduler is not None
                else None
            ),
        ),
        training=TrainingConfig(
            epochs_per_window=preset.epochs,
            gradient_accumulation_steps=preset.accumulation,
        ),
        verbosity={"info", "warning", "progress"},
    )


if __name__ == "__main__":
    from main import main

    parser = model_parser(__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument(
        "--batch-size", type=int, help="Override the batch size per GPU."
    )
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--checkpoint",
        type=Path,
        help="Initialize from a trained InpaintTrace checkpoint.",
    )
    checkpoint_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the run's rolling checkpoint.",
    )
    args = parser.parse_args()
    try:
        cfg = build_config(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    main(cfg)
