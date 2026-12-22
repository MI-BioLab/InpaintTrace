import torch

from config.experiment_config import (
    ExecutionConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    RuntimeConfig,
    SchedulerConfig,
    TestDataLoaderConfig,
    TrainDataLoaderConfig,
    TrainingConfig,
    DatasetConfig,
)

from config.component_config import ComponentConfig

from data.collate_policy import StackCollate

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
from model.impl.sparsevit import SparseViTModel
from window.strategy.all_generators import AllGenerators
from window.timeline import TIMELINE

DATASET_PATH = "dataset/hf_dataset"

cfg = ExperimentConfig(
    experiment_name="sparsevit_train_test_260730",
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
        window_strategy=ComponentConfig(builder=AllGenerators),
    ),
    test_datasets=[
        DatasetConfig(
            name="test",
            dataset_path=DATASET_PATH,
            timeline=TIMELINE,
            window_strategy=ComponentConfig(builder=AllGenerators),
        ),
    ],
    execution=ExecutionConfig(
        skip_train=False,
        reuse_model_weights=True,
        restart_from_last_window=True,
        restart_from_last_completed_checkpoint=False,
        load_checkpoint_in_window=[
            "/leonardo_scratch/large/userexternal/spandol1/inpaintbench/train_sparsevit_final_20260918/checkpoints/005/checkpoint.ckpt"
        ],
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
                    build_joint_resize(512, 512),
                ],
            },
        ),
        collate_policy=ComponentConfig(
            builder=StackCollate,
        ),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        class_balancing=True,
    ),
    test_dataloader=TestDataLoaderConfig(),
    model=ModelConfig(
        model=ComponentConfig(
            builder=SparseViTModel,
            kwargs={
                "checkpoint_path": r"model_checkpoint\sparsevit\sparsevit.pth",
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
                builder=torch.optim.lr_scheduler.OneCycleLR,
                kwargs={
                    "max_lr": 1e-3,
                },
            ),
            step_on="batch",
        ),
    ),
    training=TrainingConfig(
        epochs_per_window=1,
        gradient_accumulation_steps=1,
    ),
    verbosity={"info", "debug", "progress"},
)
