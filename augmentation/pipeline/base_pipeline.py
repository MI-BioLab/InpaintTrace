from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np
import torch
from torch import Tensor
import albumentations as A


class BasePipeline(ABC):
    """
    Base pipeline interface.
    """

    def _image_to_tensor(self, image: np.ndarray) -> Tensor:
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        return image / 255.0

    def _apply_image_transform(
        self,
        transform: A.ReplayCompose,
        image: np.ndarray,
    ):
        result = transform(image=image)
        return result["image"], result["replay"]

    def reset_seed(self, seed: int) -> None:
        """Reset the random sequence of the pipeline's transforms."""
        ...


class ImageMaskPipeline(BasePipeline):
    """
    Pipeline that supports image + mask and image only transformations, can be used for data augmentation.
    """

    def _mask_to_tensor(self, mask: np.ndarray) -> torch.Tensor:
        # ensure binary (0 or 1)
        mask = (mask > 0).astype(np.uint8)
        return torch.from_numpy(mask).unsqueeze(0).float()

    def _apply_joint_transform(
        self,
        transform: A.ReplayCompose,
        image: np.ndarray,
        mask: np.ndarray,
    ):
        result = transform(image=image, mask=mask)
        return result["image"], result["mask"], result["replay"]

    @abstractmethod
    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        image_id: str,
    ) -> Tuple[Tensor, Tensor]:
        """
        Apply augmentation transformations on images and masks.

        Args:
            image (ndarray): the image to apply transformation on.
            mask (ndarray): the mask paired to the image to apply transformation on.
            image_id (str): image id for keeping track of what images are augmented.

        Returns:
            The augmented image tensor, mask tensor, and augmentation records.
        """
        ...


class ImageOnlyPipeline(BasePipeline):
    """
    Pipeline that supports image only transformations, can be used for data augmentation.
    """

    @abstractmethod
    def __call__(
        self,
        image: np.ndarray,
        image_id: str,
    ) -> Tensor:
        """
        Apply augmentation transformations on images.

        Args:
            image (ndarray): the image to apply transformation on.
            image_id (str): image id for keeping track of what images are augmented.

        Returns:
            The augmented image tensor and augmentation records.
        """
        ...
