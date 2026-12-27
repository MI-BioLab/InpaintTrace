from collections import Counter
from typing import Iterator

import torch
from torch.utils.data import Sampler

from data.base_generator_dataset import BaseGeneratorDataset
from util.utils import flog


class ExactDistributedEvalSampler(Sampler[int]):
    """
    Distributes the underlying sampler's sequence across ranks.

    Each entry in the original sequence is assigned to exactly one rank.
    Repeated dataset indices in that sequence are valid entries.
    Additional indices are added only to equalize the number of forwards.

    The first num_real_samples indices are valid.
    Remaining indices are dummy samples and must be ignored.
    """

    def __init__(
        self,
        sampler: Sampler[int],
        num_replicas: int,
        rank: int,
    ) -> None:

        if num_replicas < 1:
            raise ValueError("num_replicas must be >= 1")

        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"Invalid rank {rank} for world size {num_replicas}")

        self.sampler = sampler
        self.num_replicas = num_replicas
        self.rank = rank

        self.total_size = len(sampler)

        # Equal number of indices on every rank.
        self.num_samples = (self.total_size + num_replicas - 1) // num_replicas

        # Number of genuine sampler entries assigned to this rank.
        self.num_real_samples = len(range(rank, self.total_size, num_replicas))

    def __iter__(self):
        # Every rank must obtain the same underlying sequence.
        indices = list(iter(self.sampler))

        if len(indices) != self.total_size:
            raise RuntimeError(
                "Underlying sampler produced an unexpected number " "of indices."
            )

        # Interleave the sequence across ranks.
        local_indices = indices[self.rank :: self.num_replicas]

        # Pad only to equalize forward counts.
        missing = self.num_samples - len(local_indices)

        if missing > 0:
            local_indices.extend(indices[:missing])

        return iter(local_indices)

    def __len__(self) -> int:
        return self.num_samples


class BalancedRepeatSampler(Sampler[int]):
    """
    Repeats dataset indices and optionally balances generators.

    Two independent mechanisms are available:

    1. Repetition
       Each sample is repeated ``repeats`` times. This is mainly useful for
       stochastic datasets where the same index can produce different
       augmentations across an epoch.

    2. Generator balancing
       When enabled and both classes are present, adjust the repeats for real
       images so their total matches that of all generated images combined.

    Examples
    --------
    Dataset indices

        [0, 1, 2]

    repeats=3

        [0,0,0,1,1,1,2,2,2]

    If ``shuffle=True`` the repeated indices are randomly permuted before being
    yielded, using the supplied generator. Pass None for an unshuffled sampler.
    """

    def __init__(
        self,
        data_source,
        repeats: int = 1,
        shuffle: bool = True,
        balance_generators: bool = False,
        *,
        generator: torch.Generator | None,
    ):
        if shuffle and generator is None:
            raise ValueError("A shuffled sampler requires an explicit generator.")
        self.data_source = data_source
        self.repeats = repeats
        self.shuffle = shuffle
        self.balance_generators = balance_generators
        self.generator = generator

        self.sample_repeats = self._compute_repeats()

    def _compute_repeats(self):

        # default: everyone gets the same augmentation factor
        sample_repeats = [self.repeats for _ in range(len(self.data_source))]

        if self.balance_generators and isinstance(
            self.data_source, BaseGeneratorDataset
        ):

            gen_counts = self.data_source.get_generator_counts()

            real = gen_counts.get("", 0)
            inpainted = len(self.data_source) - real

            if real > 0 and inpainted > 0:

                # Total number of samples produced by inpainted generators
                target_real_samples = inpainted * self.repeats

                # Real samples indices
                real_indices = [
                    idx
                    for idx in range(len(self.data_source))
                    if self.data_source.get_generator(idx) == ""
                ]

                num_real = len(real_indices)

                # Ideal repeat factor for each real image
                min_repeat = target_real_samples // num_real
                remainder = target_real_samples % num_real

                # Deterministic distribution:
                # `remainder` samples get one additional repetition
                for i, idx in enumerate(real_indices):
                    sample_repeats[idx] = min_repeat + (1 if i < remainder else 0)

        return sample_repeats

    def __len__(self) -> int:
        return sum(self.sample_repeats)

    def __iter__(self) -> Iterator[int]:

        indices = []
        for idx, repeat in enumerate(self.sample_repeats):
            indices.extend([idx] * repeat)
        indices = torch.tensor(indices)

        if self.shuffle:
            perm = torch.randperm(
                len(indices),
                generator=self.generator,
            )
            indices = indices[perm]

        yield from indices.tolist()


def inspect_sampler(cfg, fabric, sampler, dataset):

    generator_counts = Counter()

    # Compute sampled distribution without iterating the sampler.
    for idx, repeats in enumerate(sampler.sample_repeats):
        generator = dataset.get_generator(idx)
        generator_counts[generator] += repeats

    flog(
        cfg,
        fabric,
        "debug",
        f"Total sampled items: {len(sampler)}",
    )

    flog(cfg, fabric, "debug", "Generator distribution:")

    for gen, count in generator_counts.items():
        name = gen if gen != "" else "real"

        flog(
            cfg,
            fabric,
            "debug",
            f"  {name}: {count}",
        )

    flog(cfg, fabric, "debug", "\nEffective repeat factors:")

    original_counts = Counter(dataset.get_generator(i) for i in range(len(dataset)))

    for gen, original in original_counts.items():

        sampled = generator_counts[gen]

        name = gen if gen else "real"

        flog(
            cfg,
            fabric,
            "debug",
            f"  {name}: {sampled / original:.2f}x",
        )
