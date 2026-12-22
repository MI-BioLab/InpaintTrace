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
from model.impl.dinov3_only_cls_aigenbench import DINOv3ClsAIGenBench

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

from window.strategy.all_generators import AllGenerators
from window.timeline import TIMELINE

DATASET_PATH = "dataset/hf_dataset"

cfg = ExperimentConfig(
    experiment_name="dinov3_classification_aigenbench_checkpoint_1024_no_aug",
    runtime=RuntimeConfig(
        accelerator="cuda",
        devices=1,
        precision="16-mixed",
        float32_matmul_precision="high",
    ),
    train_dataset=None,
    test_datasets=[
        DatasetConfig(
            name="test",
            dataset_path=DATASET_PATH,
            timeline=TIMELINE,
            window_strategy=ComponentConfig(builder=AllGenerators),
        ),
    ],
    execution=ExecutionConfig(
        skip_train=True,
        reuse_model_weights=True,
        restart_from_last_window=False,
        restart_from_last_completed_checkpoint=False,
        load_checkpoint_in_window=[],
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
                    build_joint_resize(1024, 1024),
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
            builder=DINOv3ClsAIGenBench,  # DINOv3Mask2FormerModel,
            kwargs={
                "model_name": "dinov3_vitl16",
                "repo_name": "dinov3_repo",
                "checkpoint_path": r"D:\Workspace\InpaintBench\model_checkpoint\dinov3\checkpoints\epoch=3-step=9500.ckpt",
            },
        ),
        optimizer=ComponentConfig(
            builder=torch.optim.AdamW,
            kwargs={
                "lr": 2e-6,
                "weight_decay": 1e-4,
            },
        ),
        # schedluer parameters depending on num of batches/epochs are added afterwards
        scheduler=SchedulerConfig(
            scheduler=ComponentConfig(
                builder=torch.optim.lr_scheduler.CosineAnnealingLR,
                kwargs={"eta_min": 1e-6},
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
