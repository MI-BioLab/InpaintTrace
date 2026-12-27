from typing import List

from data.base_generator_dataset import BaseGeneratorDataset
from data.inpainting_dataset import InpaintingDataset


class GeneratorFilteredDataset(BaseGeneratorDataset):
    """
    Dataset containing every sample belonging to the selected generators.
    """

    def __init__(
        self,
        base_dataset: InpaintingDataset,
        allowed_generators: List[str],
    ) -> None:

        self.allowed_generators = set(allowed_generators)

        super().__init__(base_dataset)

    def _build_indices(self) -> None:

        for idx in range(len(self.base_dataset)):

            generator = self.base_dataset.get_generator(idx)

            if generator in self.allowed_generators:
                self.indices.append(idx)
                self.generators.append(generator)
