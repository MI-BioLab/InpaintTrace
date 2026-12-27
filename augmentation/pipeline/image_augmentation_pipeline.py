from typing import Sequence, Union, Dict, List, Tuple
import numpy as np
import albumentations as A
from torch import Tensor
from util.utils import compact_replay
from augmentation.pipeline.base_pipeline import ImageOnlyPipeline


class ImageAugmentationPipeline(ImageOnlyPipeline):
    """
    Augmentation pipeline for image only transformations.
    Does not support mask transforms.
    """

    def __init__(
        self,
        image_only_transforms: Union[A.ReplayCompose, Sequence[A.ReplayCompose]],
    ) -> None:
        """
        Args:
            image_only_transforms (Union[ReplayCompose, Sequence[ReplayCompose]]) : A series of ReplayCompose applied on the image.
        """

        if isinstance(image_only_transforms, A.ReplayCompose):
            image_only_transforms = [image_only_transforms]

        self.image_only_transforms = list(image_only_transforms)

    def reset_seed(self, seed: int) -> None:
        for transform in self.image_only_transforms:
            transform.set_random_seed(seed)

    def __call__(
        self,
        image: np.ndarray,
        _: str,
    ) -> Tuple[Tensor, List[Dict]]:

        img = image
        augmentation_records = []

        for transform in self.image_only_transforms:
            img, replay = self._apply_image_transform(
                transform,
                img,
            )
            augmentation_records.append(compact_replay(replay))

        return self._image_to_tensor(img), augmentation_records
