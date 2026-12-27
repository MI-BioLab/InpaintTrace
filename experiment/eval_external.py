"""Evaluate one detector on TGIF, TGIF2, BRGen, and SAGID."""

from pathlib import Path

from config.experiment_config import DatasetConfig, ExperimentConfig
from data.setup_data import _load_dataset_split
from experiment import eval as benchmark_eval
from experiment._presets import DATASET, RESULTS
from util.constants import TEST_SPLIT

DATASETS = ("tgif", "tgif2", "brgen", "sagid")


def build_config(
    model: str,
    *,
    dataset_root: Path = DATASET.parent,
    weights: Path | None = None,
    checkpoint: Path | None = None,
    results: Path = RESULTS,
    accelerator: str = "cuda",
) -> ExperimentConfig:
    cfg = benchmark_eval.build_config(
        model,
        weights=weights,
        checkpoint=checkpoint,
        results=results,
        accelerator=accelerator,
    )
    cfg.experiment_name = f"eval_external_{model}"
    cfg.test_dataloader.class_balancing = False
    cfg.test_datasets = []
    for name in DATASETS:
        path = str(dataset_root / f"hf_dataset_{name}")
        split = _load_dataset_split(path, TEST_SPLIT)
        timeline = sorted(
            generator for generator in split.unique("generator") if generator
        )
        cfg.test_datasets.append(DatasetConfig(name, path, timeline))
    return cfg


if __name__ == "__main__":
    from main import main

    parser = benchmark_eval.evaluation_parser(__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET.parent)
    args = parser.parse_args()
    try:
        cfg = build_config(**vars(args))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    main(cfg)
