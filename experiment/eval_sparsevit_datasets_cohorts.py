from functools import partial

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

TGIF_PATH = "dataset/hf_dataset_tgif"
TGIF2_PATH = "dataset/hf_dataset_tgif2"
TGIF2_GENERATORS = ("flux-1-schnell", "flux-1dev", "flux-1-fill-dev")
SAGID_PATH = r"C:\Users\Serafino\Downloads\hf_dataset_sagid"
SAGID_FR_GENERATORS = ("mixed", "hdpainter", "powerpaint", "brushnet", "controlnet")
SAGID_SP_GENERATORS = (
    "mixed",
    "removeanything",
    "hdpainter",
    "powerpaint",
    "brushnet",
    "inpaintanything",
)

COHORTS = (
    # ("tgif2_inpainting", TGIF2_PATH, TGIF2_GENERATORS, "inpainting"),
    # ("tgif2_splicing", TGIF2_PATH, TGIF2_GENERATORS, "splicing"),
    # ("tgif_sd2_splicing", TGIF_PATH, ("SD2",), "splicing"),
    # ("tgif_firefly_splicing", TGIF_PATH, ("firefly",), "splicing"),
    # ("tgif_sd2_inpainting", TGIF_PATH, ("SD2",), "inpaint"),
    # ("tgif_sdxl_inpainting", TGIF_PATH, ("SDXL",), "inpaint"),
    ("sagid_fr", SAGID_PATH, SAGID_FR_GENERATORS, "inpaint"),
    ("sagid_sp", SAGID_PATH, SAGID_SP_GENERATORS, "splicing"),
)


def keep_manipulated_sample(sample, *, generators, inpaint_type):
    return (
        sample["label"] == 1
        and sample["generator"] in generators
        and sample["inpaint_type"] == inpaint_type
    )


cfg = ExperimentConfig(
    experiment_name="eval_sparsevit_sagid_fr_sp",
    runtime=RuntimeConfig(accelerator="cuda", devices=1, precision="16-mixed"),
    train_dataset=None,
    test_datasets=[
        DatasetConfig(
            name=name,
            dataset_path=path,
            timeline=list(generators),
            window_strategy=ComponentConfig(AllGenerators),
            selector=partial(
                keep_manipulated_sample,
                generators=generators,
                inpaint_type=inpaint_type,
            ),
        )
        for name, path, generators, inpaint_type in COHORTS
    ],
    execution=ExecutionConfig(
        skip_train=True,
        load_checkpoint_in_window=[
            r"D:\Workspace\benchmark_results\final_data\train_sparsevit_final_20260918\checkpoints\005\checkpoint.ckpt"
        ],
    ),
    output=OutputConfig(save_masks_as_img=True, save_masks_mode="window"),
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
