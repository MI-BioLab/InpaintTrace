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
from model.impl.dinov3_only_cls import DINOv3ClsLinearHead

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

from util.constants import RESULT_FOLDER
from window.strategy.past_period import PastPeriod
from window.timeline import TIMELINE

DATASET_PATH = "dataset/hf_dataset_mini"

cfg = ExperimentConfig(
    experiment_name="dinov3_classification_test_onecycle",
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
        restart_from_last_window=True,
        restart_from_last_completed_checkpoint=False,
        load_checkpoint_in_window=[
            r"C:\Users\Serafino\Downloads\dino3_checkpoint.ckpt"
        ],
    ),
    output=OutputConfig(
        result_folder=RESULT_FOLDER,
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
            builder=DINOv3ClsLinearHead,  # DINOv3Mask2FormerModel,
            kwargs={
                "model_name": "dinov3_vitl16",
                "repo_name": "dinov3_repo",
                "checkpoint_path": r"model_checkpoint\\dinov3\\checkpoints\\dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
            },
        ),
        optimizer=ComponentConfig(
            builder=torch.optim.AdamW,
            kwargs={
                "lr": 5e-6,
                "weight_decay": 1e-4,
            },
        ),
        # schedluer parameters depending on num of batches/epochs are added afterwards
        scheduler=SchedulerConfig(
            scheduler=ComponentConfig(
                builder=torch.optim.lr_scheduler.OneCycleLR,
                kwargs={
                    "max_lr": 1e-5,
                    "pct_start": 0.3,
                    "anneal_strategy": "cos",
                    "div_factor": 2.0,
                    "final_div_factor": 5.0,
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
