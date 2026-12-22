"""Train Mesorch and evaluate three period strategies."""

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
    TrainDataLoaderConfig,
    TrainingConfig,
)
from data.collate_policy import StackCollate
from model.impl.mesorch import MesorchModel
from window.strategy.next_period import NextPeriod
from window.strategy.past_period import PastPeriod
from window.strategy.whole_period import WholePeriod
from window.timeline import TIMELINE

DATASET_PATH = "/leonardo_scratch/fast/IscrC_IQGEN/datasets/hf_dataset"

cfg = ExperimentConfig(
    experiment_name="train_mesorch_periods",
    runtime=RuntimeConfig(
        accelerator="cuda",
        devices=2,
        strategy="ddp_find_unused_parameters_true",
        precision="16-mixed",
        float32_matmul_precision="high",
    ),
    train_dataset=DatasetConfig(
        name="training",
        dataset_path=DATASET_PATH,
        timeline=list(TIMELINE),
        window_strategy=ComponentConfig(builder=PastPeriod),
        selector=None,
    ),
    test_datasets=[
        DatasetConfig(
            name="past_period",
            dataset_path=DATASET_PATH,
            timeline=list(TIMELINE),
            window_strategy=ComponentConfig(builder=PastPeriod),
            selector=None,
        ),
        DatasetConfig(
            name="next_period",
            dataset_path=DATASET_PATH,
            timeline=list(TIMELINE),
            window_strategy=ComponentConfig(builder=NextPeriod),
            selector=None,
        ),
        DatasetConfig(
            name="whole_period",
            dataset_path=DATASET_PATH,
            timeline=list(TIMELINE),
            window_strategy=ComponentConfig(builder=WholePeriod),
            selector=None,
        ),
    ],
    execution=ExecutionConfig(
        skip_train=False,
        reuse_model_weights=True,
        restart_from_last_window=True,
        restart_from_last_completed_checkpoint=True,
        load_checkpoint_in_window=[],
    ),
    output=OutputConfig(
        result_folder="/leonardo_scratch/large/userexternal/spandol1/inpaintbench",
        save_masks_as_img=True,
        save_masks_as_np=False,
        save_masks_mode="window",
    ),
    train_dataloader=TrainDataLoaderConfig(
        # Two accumulation steps keep the effective batch at 64 on two GPUs.
        batch_size=16,
        sample_multiplier=4,
        train_transform=ComponentConfig(
            builder=InpaintAugmentationPipeline,
            kwargs={
                "image_only_transforms": [
                    build_image_only_transform_1(),
                    build_image_only_transform_2(),
                ],
                "joint_transforms": [
                    build_joint_transform_1(),
                    build_joint_transform_2(),
                    build_joint_resize(512, 512),
                ],
            },
        ),
        collate_policy=ComponentConfig(builder=StackCollate),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        class_balancing=True,
    ),
    test_dataloader=TestDataLoaderConfig(
        num_workers=0,
        pin_memory=False,
        class_balancing=True,
    ),
    model=ModelConfig(
        model=ComponentConfig(
            builder=MesorchModel,
            kwargs={
                "checkpoint_path": r"/leonardo_work/IscrC_IQGEN/inpainting/model_checkpoint/mesorch/mesorch/mesorch-98.pth"
            },
        ),
        optimizer=ComponentConfig(
            builder=torch.optim.AdamW,
            kwargs={"lr": 3e-5, "weight_decay": 1e-4},
        ),
        scheduler=SchedulerConfig(
            scheduler=ComponentConfig(
                builder=torch.optim.lr_scheduler.CosineAnnealingLR,
                kwargs={"eta_min": 1e-6},
            ),
            step_on="batch",
            resolve_kwargs=None,
        ),
    ),
    training=TrainingConfig(
        epochs_per_window=8,
        segmentation_threshold=0.5,
        classification_threshold=0.5,
        gradient_accumulation_steps=2,
    ),
    verbosity={"info", "debug", "warninig", "progress"},
)


if __name__ == "__main__":
    from main import main

    main(cfg)
