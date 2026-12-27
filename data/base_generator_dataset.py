from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, List

from torch.utils.data import Dataset

from data.inpainting_dataset import InpaintingDataset


class BaseGeneratorDataset(Dataset, ABC):
    """
    Base dataset filtering samples according to generator selection.

    Subclasses are responsible only for building the list of retained
    dataset indices. This base class provides all common functionality,
    including metadata access and generator statistics.
    """

    def __init__(self, base_dataset: InpaintingDataset) -> None:

        self.base_dataset = base_dataset

        self.indices: List[int] = []
        self.generators: List[str] = []

        self._build_indices()

        self.generator_counts = Counter(self.generators)

    @abstractmethod
    def _build_indices(self) -> None:
        """
        Populate ``self.indices`` and ``self.generators``.
        """
        ...

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.base_dataset[self.indices[idx]]

    def get_generator(self, idx: int) -> str:
        """
        Get generator without decoding image.
        """
        return self.generators[idx]

    def get_generator_counts(self) -> Dict[str, int]:
        """
        Number of samples per generator.
        """
        return dict(self.generator_counts)

    def get_generators(self) -> List[str]:
        """
        List of available generators.
        """
        return list(self.generator_counts.keys())
