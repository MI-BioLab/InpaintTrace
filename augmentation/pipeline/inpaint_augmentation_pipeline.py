from typing import Sequence, Tuple, Union, Dict, List
import numpy as np
import albumentations as A
from torch import Tensor
from util.utils import compact_replay
from augmentation.pipeline.base_pipeline import ImageMaskPipeline


class InpaintAugmentationPipeline(ImageMaskPipeline):
    """
    Augmentation pipeline for image and mask transformations.

    Apply an image-only transform followed by a joint transform while both lists
    have entries. Apply any remaining transforms in their original order.
    """

    def __init__(
        self,
        image_only_transforms: Union[A.ReplayCompose, Sequence[A.ReplayCompose]],
        joint_transforms: Union[A.ReplayCompose, Sequence[A.ReplayCompose]],
    ) -> None:
        """
        Args:
            image_only_transforms:
                One or more image-only transformation pipelines.

            joint_transforms:
                One or more transformation pipelines applied jointly to the image
                and its corresponding mask.

        Raises:
            ValueError:
                If both transformation lists are empty.
        """

        if isinstance(joint_transforms, A.ReplayCompose):
            joint_transforms = [joint_transforms]

        if isinstance(image_only_transforms, A.ReplayCompose):
            image_only_transforms = [image_only_transforms]

        self.joint_transforms = list(joint_transforms)
        self.image_only_transforms = list(image_only_transforms)

        if not self.image_only_transforms and not self.joint_transforms:
            raise ValueError(
                "At least one image-only or joint transform must be provided."
            )

    def reset_seed(self, seed: int) -> None:
        for transform in (*self.image_only_transforms, *self.joint_transforms):
            transform.set_random_seed(seed)

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        _: str,
    ) -> Tuple[Tensor, Tensor, List[Dict]]:

        img = image
        msk = mask

        augmentation_records = []

        n_image = len(self.image_only_transforms)
        n_joint = len(self.joint_transforms)
        n_shared = min(n_image, n_joint)

        # Alternate while both lists still have transforms
        for i in range(n_shared):

            img, replay = self._apply_image_transform(
                self.image_only_transforms[i],
                img,
            )
            augmentation_records.append(compact_replay(replay))

            img, msk, replay = self._apply_joint_transform(
                self.joint_transforms[i],
                img,
                msk,
            )
            augmentation_records.append(compact_replay(replay))

        # Remaining image-only transforms
        for transform in self.image_only_transforms[n_shared:]:
            img, replay = self._apply_image_transform(
                transform,
                img,
            )
            augmentation_records.append(compact_replay(replay))

        # Remaining joint transforms
        for transform in self.joint_transforms[n_shared:]:
            img, msk, replay = self._apply_joint_transform(
                transform,
                img,
                msk,
            )
            augmentation_records.append(compact_replay(replay))

        return (
            self._image_to_tensor(img),
            self._mask_to_tensor(msk),
            augmentation_records,
        )
