import json
import posixpath
from functools import partial
from os import fspath
from typing import Any, Dict, List

from datasets import Dataset, Image
from datasets.config import DATASETDICT_JSON_FILENAME
from fsspec.core import url_to_fs
from lightning import Fabric
import torch
from torch.utils.data import DataLoader, get_worker_info

from config.experiment_config import DatasetConfig, ExperimentConfig
from data.collate_policy import StackCollate
from data.dataloader import build_dataloader, collate_fn
from data.generator_filtered_dataset import GeneratorFilteredDataset
from data.inpainting_dataset import InpaintingDataset
from data.replay_generator_filtered_dataset import ReplayGeneratorFilteredDataset
from data.sampler import (
    BalancedRepeatSampler,
    ExactDistributedEvalSampler,
    inspect_sampler,
)
from util.constants import TEST_SPLIT, TRAIN_SPLIT
from util.utils import flog
from window.window import ReplaySource


def _dataset_path(spec: DatasetConfig) -> str:
    try:
        path = fspath(spec.dataset_path)
    except TypeError:
        path = None
    if not isinstance(path, str):
        raise TypeError(
            f"Dataset {spec.name!r} needs a string or Path for dataset_path, "
            f"got {type(spec.dataset_path).__name__}."
        )
    return path


def _load_dataset_split(dataset_path: str, split: str) -> Dataset:
    """Open one split directly, with standalone datasets allowed for evaluation."""
    fs, root = url_to_fs(dataset_path)
    manifest_path = posixpath.join(root, DATASETDICT_JSON_FILENAME)

    if not fs.isfile(manifest_path):
        if split == TEST_SPLIT:
            return Dataset.load_from_disk(dataset_path)
        raise FileNotFoundError(
            f"Training requires a saved DatasetDict. No manifest found at {manifest_path!r}."
        )

    with fs.open(manifest_path, "r", encoding="utf-8") as manifest:
        available_splits = json.load(manifest)["splits"]

    if split not in available_splits:
        raise ValueError(f"Dataset at {dataset_path!r} has no {split!r} split.")

    # Loading a DatasetDict from its root opens every split.
    return Dataset.load_from_disk(fs.unstrip_protocol(posixpath.join(root, split)))


def _select_samples(dataset: Dataset, spec: DatasetConfig) -> list[int] | None:
    """Return original row indices using only the split's metadata columns."""
    selector = spec.selector
    if selector is None:
        return None
    if not callable(selector):
        raise TypeError(f"Selector for dataset {spec.name!r} must be callable.")

    fields = [
        name
        for name, feature in dataset.features.items()
        if name not in {"image", "mask"} and not isinstance(feature, Image)
    ]
    metadata = (
        dataset.select_columns(fields).with_format(None)
        if fields
        else ({} for _ in range(len(dataset)))
    )
    selected = []
    for index, sample in enumerate(metadata):
        try:
            if selector(sample):
                selected.append(index)
        except KeyError as exc:
            raise ValueError(
                f"Selector for dataset {spec.name!r} could not read metadata "
                f"field {exc} at source row {index}."
            ) from exc

    if not selected:
        raise ValueError(f"Selector for dataset {spec.name!r} rejected all samples.")
    return selected if len(selected) != len(dataset) else None


def setup_experiment_datasets(
    cfg: ExperimentConfig,
) -> tuple[InpaintingDataset | None, dict[str, InpaintingDataset]]:
    """Load one training split and the configured evaluation splits."""
    train = None
    if not cfg.execution.skip_train:
        spec = cfg.train_dataset
        if spec is None:
            raise ValueError("Training requires train_dataset.")
        training_split = _load_dataset_split(_dataset_path(spec), TRAIN_SPLIT)
        selected = _select_samples(training_split, spec)
        transform = cfg.train_dataloader.train_transform
        train = InpaintingDataset(
            training_split,
            pipeline=transform.builder(**transform.kwargs),
            source_indices=selected,
        )

    tests = {}
    test_splits = {}
    for spec in cfg.test_datasets:
        path = _dataset_path(spec)
        if path not in test_splits:
            test_splits[path] = _load_dataset_split(path, TEST_SPLIT)
        split = test_splits[path]
        tests[spec.name] = InpaintingDataset(
            split,
            pipeline=None,
            is_test_dataset=True,
            source_indices=_select_samples(split, spec),
        )
    return train, tests


def setup_train_dataloader(
    cfg: ExperimentConfig,
    dataset: InpaintingDataset,
    window: Dict[str, Any],
    fabric: Fabric,
    *,
    sampler_generator: torch.Generator,
    worker_generator: torch.Generator,
) -> DataLoader:
    """Build a Fabric-prepared loader that leaves training batches on the host."""

    replay_generators: List[ReplaySource] = window["replay_generators"]
    if len(replay_generators) == 0:
        filtered_dataset = GeneratorFilteredDataset(
            dataset,
            allowed_generators=window["current_generators"],
        )
    else:
        filtered_dataset = ReplayGeneratorFilteredDataset(
            dataset,
            current_generators=window["current_generators"],
            replay_generators=replay_generators,
            seed=cfg.training.seed,
        )

    if not len(filtered_dataset):
        raise ValueError(f"Training window {window['index']} has no eligible samples.")

    flog(
        cfg,
        fabric,
        "info",
        (
            f"Number of images for training (pre-augmentation): {len(filtered_dataset)} ({filtered_dataset.get_generator_counts()})"
        ),
    )

    dataloader = fabric.setup_dataloaders(
        build_dataloader(
            cfg,
            fabric,
            filtered_dataset,
            sampler_generator=sampler_generator,
            worker_generator=worker_generator,
        ),
        # The trainer can inspect an accumulation group's masks before moving
        # each complete batch to the device for forward and backward.
        move_to_device=False,
    )
    if not len(dataloader):
        raise ValueError(
            f"Training window {window['index']} has no batches. "
            "Check the selected sample count, batch size, and drop_last."
        )
    return dataloader


def _seed_evaluation_worker(worker_id: int) -> None:
    dataset = get_worker_info().dataset.base_dataset
    dataset.reset_evaluation_seed(torch.initial_seed() % (2**32))


def setup_test_dataloader(
    cfg: ExperimentConfig,
    dataset: InpaintingDataset,
    window: Dict[str, Any],
    fabric: Fabric,
    *,
    name: str,
    worker_generator: torch.Generator,
) -> DataLoader:
    """Build a batch-size-one evaluation loader for the window's current generators."""

    filtered_dataset = GeneratorFilteredDataset(
        dataset,
        allowed_generators=window["current_generators"],
    )
    if not len(filtered_dataset):
        raise ValueError(
            f"Evaluation dataset {name!r} has no samples in window "
            f"{window['index']} for generators {window['current_generators']}."
        )
    missing = sorted(
        set(window["current_generators"])
        - filtered_dataset.get_generator_counts().keys()
        - {""}
    )
    if missing:
        flog(
            cfg,
            fabric,
            "warning",
            f"Evaluation dataset {name!r} is missing generators {missing}.",
        )
    options = cfg.test_dataloader

    # sampler
    base_sampler = BalancedRepeatSampler(
        filtered_dataset,
        repeats=1,
        shuffle=False,
        balance_generators=options.class_balancing,
        generator=None,
    )
    flog(
        cfg,
        fabric,
        "info",
        f"Evaluation dataset {name}: {len(filtered_dataset)} window samples, "
        f"{len(base_sampler)} samples after balancing.",
    )

    inspect_sampler(cfg, fabric, base_sampler, filtered_dataset)

    # Distribute the sequence across ranks.
    sampler = ExactDistributedEvalSampler(
        sampler=base_sampler,
        num_replicas=fabric.world_size,
        rank=fabric.global_rank,
    )

    TEST_BATCH_SIZE = 1
    policy = StackCollate(True)

    dataloader = DataLoader(
        filtered_dataset,
        batch_size=TEST_BATCH_SIZE,
        num_workers=options.num_workers,
        pin_memory=options.pin_memory,
        sampler=sampler,
        collate_fn=partial(collate_fn, policy=policy),
        drop_last=False,
        generator=worker_generator,
        worker_init_fn=_seed_evaluation_worker,
    )

    # We already distributed the samples ourselves.
    # Fabric must not replace our sampler.
    dataloader = fabric.setup_dataloaders(
        dataloader,
        use_distributed_sampler=False,
    )

    return dataloader
