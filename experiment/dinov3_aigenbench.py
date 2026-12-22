import torch

from config.experiment_config import (
    ExecutionConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    RuntimeConfig,
    TestDataLoaderConfig,
    TrainDataLoaderConfig,
    TrainingConfig,
    DatasetConfig,
)

from config.component_config import ComponentConfig

from data.collate_policy import ResizeCollate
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

DEVICES = 1

DATASET_PATH = (
    "dataset/hf_dataset"  # "/leonardo_work/IscrC_IQGEN/inpainting/dataset/hf_dataset",
)

cfg = ExperimentConfig(
    experiment_name="dinov3_cls_aigenbench_no_eval_aug_normalized",
    runtime=RuntimeConfig(
        accelerator="cuda",
        devices=DEVICES,
        strategy="auto",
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
        skip_train=True,
        reuse_model_weights=True,
        restart_from_last_window=True,
        restart_from_last_completed_checkpoint=False,
        # load_checkpoint_in_window=["/leonardo_work/IscrC_DID/dinov3_aigenbench_best_of/experiment_DINOv3_tune_resize_soft_train_aug_am4_epochs4/epoch=3-step=9500.ckpt"],
    ),
    output=OutputConfig(
        result_folder="results",  # "/leonardo_scratch/large/userexternal/spandol1/inpaintbench",
        save_masks_as_img=True,
        save_masks_mode="window",
    ),
    train_dataloader=TrainDataLoaderConfig(
        batch_size=16 // DEVICES,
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
                    build_joint_resize(256, 256),
                ],
            },
        ),
        collate_policy=ComponentConfig(
            builder=ResizeCollate,
        ),
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        class_balancing=True,
    ),
    test_dataloader=TestDataLoaderConfig(),
    model=ModelConfig(
        model=ComponentConfig(
            builder=DINOv3ClsAIGenBench,
            kwargs={
                "model_name": "dinov3_vitl16",
                "repo_name": "dinov3_repo",
                "checkpoint_path": r"D:\Workspace\InpaintBench\model_checkpoint\dinov3\checkpoints\epoch=3-step=9500.ckpt",
                "num_classes": 1,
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
        scheduler=None,
        # SchedulerConfig(
        #    scheduler=ComponentConfig(
        #        builder=torch.optim.lr_scheduler.CosineAnnealingLR,
        #        kwargs={"eta_min": 1e-6},
        #    ),
        #    step_on="batch",
        # ),
    ),
    training=TrainingConfig(
        epochs_per_window=10,
        gradient_accumulation_steps=4,
    ),
    verbosity={"info", "debug", "progress", "warning"},
)
