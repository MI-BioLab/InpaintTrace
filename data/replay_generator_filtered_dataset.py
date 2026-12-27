import random
from typing import Dict, List

from data.base_generator_dataset import BaseGeneratorDataset
from data.inpainting_dataset import InpaintingDataset
from window.window import ReplaySource


class ReplayGeneratorFilteredDataset(BaseGeneratorDataset):
    """
    Dataset composed of:

    - all samples from the current generators
    - a fraction of samples from replay generators

    Replay fractions are applied independently for each replay generator.
    """

    def __init__(
        self,
        base_dataset: InpaintingDataset,
        current_generators: List[str],
        replay_generators: List[ReplaySource],
        seed: int,
    ) -> None:

        self.current_generators = tuple(dict.fromkeys(current_generators))
        self.replay_generators = replay_generators
        self.seed = seed

        super().__init__(base_dataset)

    def _build_indices(self) -> None:

        rng = random.Random(self.seed)

        #
        # First collect indices grouped by generator
        #
        generator_to_indices: Dict[str, List[int]] = {}

        all_generators = set(self.current_generators) | {
            r.generator for r in self.replay_generators
        }

        for idx in range(len(self.base_dataset)):

            gen = self.base_dataset.get_generator(idx)

            if gen in all_generators:
                generator_to_indices.setdefault(gen, []).append(idx)

        #
        # Current generators -> keep everything
        #
        for gen in self.current_generators:

            for idx in generator_to_indices.get(gen, []):

                self.indices.append(idx)
                self.generators.append(gen)

        #
        # Replay generators -> keep only a percentage
        #
        for replay in self.replay_generators:

            available = generator_to_indices.get(replay.generator, [])

            if len(available) == 0:
                continue

            keep = round(len(available) * replay.fraction)

            keep = max(1, min(len(available), keep))

            selected = rng.sample(available, keep)

            for idx in selected:
                self.indices.append(idx)
                self.generators.append(replay.generator)
