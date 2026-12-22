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

DATASET_PATH = r"D:\Workspace\InpaintBench\dataset\hf_dataset_brgen"  # r"D:\Workspace\InpaintBench\dataset\hf_dataset_sagid", #coverage
GENERATOR_TIMELINE = ["brushnet", "lama", "mat", "powerpaint", "sdxl-inpaint"]
# ["mixed","removeanything","hdpainter","powerpaint","brushnet","inpaintanything","controlnet"] ["brushnet", "lama", "mat", "powerpaint", "sdxl-inpaint"] #["firefly", "SD2", "SDXL"] #["firefly", "SD2", "SDXL"]  #["brushnet", "lama", "mat", "powerpaint", "sdxl-inpaint"]  #["flux-1-schnell","flux-1dev","flux-1-fill-dev"] #["COVERAGE"] #TIMELINE,

cfg = ExperimentConfig(
    experiment_name="eval_sparsevit_br_gen_run3",
    runtime=RuntimeConfig(
        accelerator="cuda",
        devices=1,
        precision="16-mixed",
        float32_matmul_precision="high",
    ),
    train_dataset=DatasetConfig(
        name="training",
        dataset_path=DATASET_PATH,
        timeline=GENERATOR_TIMELINE,
        window_strategy=ComponentConfig(builder=AllGenerators),
    ),
    test_datasets=[
        DatasetConfig(
            name="test",
            dataset_path=DATASET_PATH,
            timeline=GENERATOR_TIMELINE,
            window_strategy=ComponentConfig(builder=AllGenerators),
        ),
    ],
    execution=ExecutionConfig(
        skip_train=True,
        reuse_model_weights=True,
        restart_from_last_window=True,
        restart_from_last_completed_checkpoint=False,
        load_checkpoint_in_window=[
            r"D:\Workspace\benchmark_results\final_data\train_sparsevit_final_20260918\checkpoints\005\checkpoint.ckpt"
        ],
    ),
    output=OutputConfig(
        result_folder="results",
        save_masks_as_img=False,
        save_masks_mode="window",
    ),
    train_dataloader=TrainDataLoaderConfig(
        batch_size=32,
        sample_multiplier=1,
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
        class_balancing=False,
    ),
    test_dataloader=TestDataLoaderConfig(class_balancing=False),
    model=ModelConfig(
        model=ComponentConfig(
            builder=SparseViTModel,
            kwargs={
                "checkpoint_path": r"D:\Workspace\InpaintBench\model_checkpoint\sparsevit\sparsevit.pth",
            },
        ),
        optimizer=ComponentConfig(
            builder=torch.optim.AdamW,
            kwargs={
                "lr": 3e-5,
                "weight_decay": 1e-4,
            },
        ),
        scheduler=None,
    ),
    training=TrainingConfig(
        epochs_per_window=1,
        gradient_accumulation_steps=1,
    ),
    verbosity={"info", "debug", "progress"},
)
