from model.impl.unet_seg_model import UNetSegModel
import torch

from config.experiment_config import (
    ExperimentConfig,
    RuntimeConfig,
    ExecutionConfig,
    OutputConfig,
    ModelConfig,
    SchedulerConfig,
    TestDataLoaderConfig,
    TrainDataLoaderConfig,
    TrainingConfig,
    DatasetConfig,
)

from config.component_config import ComponentConfig


from augmentation.pipeline.inpaint_augmentation_pipeline import (
    InpaintAugmentationPipeline,
)

from augmentation.transform.augmentation_transforms import (
    build_image_only_transform_1,
    build_image_only_transform_2,
    build_joint_transform_1,
    build_joint_transform_2,
)
from data.collate_policy import StackCollate
from window.strategy.past_period import PastPeriod
from window.timeline import TIMELINE

DATASET_PATH = "dataset/hf_dataset_mini"

cfg = ExperimentConfig(
    experiment_name="unetsegmodel_debug_test_260729",
    runtime=RuntimeConfig(
        accelerator="cuda",
        devices=1,
        precision="16-mixed",
        float32_matmul_precision="high",
    ),
    train_dataset=DatasetConfig(
        name="training",
        dataset_path=DATASET_PATH,
        timeline=TIMELINE,
        window_strategy=ComponentConfig(builder=PastPeriod),
    ),
    test_datasets=[
        DatasetConfig(
            name="test",
            dataset_path=DATASET_PATH,
            timeline=TIMELINE,
            window_strategy=ComponentConfig(builder=PastPeriod),
        ),
    ],
    execution=ExecutionConfig(
        skip_train=False,
        reuse_model_weights=True,
        restart_from_last_window=False,
        restart_from_last_completed_checkpoint=False,
    ),
    output=OutputConfig(
        save_masks_as_img=True,
        save_masks_mode="window",
    ),
    train_dataloader=TrainDataLoaderConfig(
        batch_size=32,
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
                ],
            },
        ),
        collate_policy=ComponentConfig(
            builder=StackCollate,
        ),
    ),
    test_dataloader=TestDataLoaderConfig(),
    model=ModelConfig(
        model=ComponentConfig(
            builder=UNetSegModel,
            kwargs={
                "target_size": (256, 256),
            },
        ),
        optimizer=ComponentConfig(
            builder=torch.optim.AdamW,
            kwargs={
                "lr": 3e-5,
                "weight_decay": 1e-4,
            },
        ),
        scheduler=SchedulerConfig(
            scheduler=ComponentConfig(
                builder=torch.optim.lr_scheduler.OneCycleLR,  # torch.optim.lr_scheduler.CosineAnnealingLR,
                kwargs={
                    "max_lr": 1e-3,
                },
            ),
            step_on="batch",
        ),
    ),
    training=TrainingConfig(
        epochs_per_window=1,
    ),
    verbosity={"info", "debug", "progress"},
)
