from functools import partial
from typing import Dict, List
from lightning import Fabric
import torch
from torch.utils.data import DataLoader, get_worker_info

from config.experiment_config import ExperimentConfig
from data.collate_policy import CollatePolicy
from data.sampler import BalancedRepeatSampler, inspect_sampler


def _seed_training_worker(worker_id: int) -> None:
    get_worker_info().dataset.base_dataset.reset_seed(torch.initial_seed() % (2**32))


def build_dataloader(
    cfg: ExperimentConfig,
    fabric: Fabric,
    dataset,
    *,
    sampler_generator: torch.Generator,
    worker_generator: torch.Generator,
) -> DataLoader:
    """
    Build DataLoader.

    Args:
        cfg (ExperimentConfig): Config
        fabric (Fabric): fabric instance.
        dataset: Dataset instance.
        sampler_generator: Random stream shared across ranks for shuffling.
        worker_generator: Rank-local random stream for the loader's workers.

    Returns:
        DataLoader: the created dataloader.
    """

    options = cfg.train_dataloader

    # sampler
    sampler = BalancedRepeatSampler(
        dataset,
        repeats=options.sample_multiplier,
        shuffle=options.shuffle,
        balance_generators=options.class_balancing,
        generator=sampler_generator,
    )

    inspect_sampler(cfg, fabric, sampler, dataset)

    policy = options.collate_policy.builder(**options.collate_policy.kwargs)

    return DataLoader(
        dataset,
        batch_size=options.batch_size,
        num_workers=options.num_workers,
        pin_memory=options.pin_memory,
        drop_last=options.drop_last,
        sampler=sampler,
        generator=worker_generator,
        worker_init_fn=_seed_training_worker,
        collate_fn=partial(collate_fn, policy=policy),
    )


def collate_fn(batch: List[Dict], policy: CollatePolicy) -> Dict:
    """
    Custom collate function handling augmented samples.

    Args:
        batch (List[Dict]): Batch of augmented samples.
        policy (CollatePolicy): Collate policy for batch creation.

    Returns:
        Dict: Stacked batch.
    """

    batch_dict = policy.stack(batch)

    batch_dict.update(
        {
            "generator": [item["generator"] for item in batch],
            "origin_dataset": [item["origin_dataset"] for item in batch],
            "image_id": [item["image_id"] for item in batch],
            "original_size": torch.tensor(
                [
                    (h, w)
                    for h, w in zip(
                        [item["original_height"] for item in batch],
                        [item["original_width"] for item in batch],
                    )
                ],
                dtype=torch.int32,
            ),
            "augmentation": [item["augmentation"] for item in batch],
            "index": [item["index"] for item in batch],
        }
    )
    return batch_dict
