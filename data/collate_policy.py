from abc import ABC, abstractmethod
from typing import List, Dict, Literal
import torch
import torch.nn.functional as F


class CollatePolicy(ABC):
    """
    Base interface for DataLoader collation policies.

    A collate policy receives a list of dataset samples and combines them into
    a single batch suitable for model inference or training.

    Each sample is expected to be a dictionary containing at least the keys
    ``"image"``, ``"mask"``, and ``"label"``.
    """

    @abstractmethod
    def stack(self, batch: List[Dict]) -> Dict:
        """
        Collate a list of dataset samples into a batch.

        Args:
            batch:
                List of samples returned by the dataset.

        Returns:
            A dictionary containing the batched tensors.
        """
        ...


class StackCollate(CollatePolicy):
    """
    Collate samples by stacking tensors without modifying their size.

    All images and masks in the batch must already have identical spatial
    dimensions. If any sample has a different size, an exception is raised.
    """

    def __init__(self, is_test=False):
        self.is_test = is_test

    def stack(self, batch):

        images = [x["image"] for x in batch]
        masks = [x["mask"] for x in batch]

        image_shape = images[0].shape
        mask_shape = masks[0].shape

        for img, msk in zip(images, masks):
            if img.shape != image_shape:
                raise RuntimeError(
                    "StackCollate requires all images of the batch to have identical size."
                )
            if msk.shape != mask_shape:
                raise RuntimeError(
                    "StackCollate requires all masks of the batch to have identical size."
                )
            if not self.is_test and img.shape[-2:] != msk.shape[-2:]:
                raise RuntimeError(
                    f"Image and mask spatial sizes differ during collate: "
                    f"image={img.shape[-2:]}, mask={msk.shape[-2:]},"
                )

        return {
            "image": torch.stack(images),
            "mask": torch.stack(masks),
            "label": torch.stack([x["label"] for x in batch]),
        }


class PadCollate(CollatePolicy):
    """
    Collate samples by padding them to a common spatial size.

    Images and masks are padded to the largest height and width present in the
    batch. Original image content is preserved without rescaling.

    Image tensors are padded using the configured image padding value, while
    masks are always padded with zeros.
    """

    def __init__(
        self,
        image_pad_value: float = 0.0,
    ):
        """
        Args:
            image_pad_value:
                Constant value used when padding image tensors.
        """
        self.image_pad_value = image_pad_value

    def stack(self, batch):

        images = [x["image"] for x in batch]
        masks = [x["mask"] for x in batch]

        for img, mask in zip(images, masks):
            if img.shape[-2:] != mask.shape[-2:]:
                raise RuntimeError(
                    "Image and mask spatial sizes differ: "
                    f"{img.shape[-2:]} vs {mask.shape[-2:]}"
                )

        H = max(img.shape[-2] for img in images)
        W = max(img.shape[-1] for img in images)

        padded_images = []
        padded_masks = []

        for img, mask in zip(images, masks):

            h, w = img.shape[-2:]

            padded_images.append(
                F.pad(
                    img,
                    (0, W - w, 0, H - h),
                    mode="constant",
                    value=self.image_pad_value,
                )
            )

            padded_masks.append(
                F.pad(
                    mask,
                    (0, W - w, 0, H - h),
                    mode="constant",
                    value=0.0,
                )
            )
        return {
            "image": torch.stack(padded_images),
            "mask": torch.stack(padded_masks),
            "label": torch.stack([x["label"] for x in batch]),
        }


class ResizeCollate(CollatePolicy):
    """
    Collate samples by resizing every image and mask to a common resolution.

    The target resolution is determined from the samples in the current batch.

    Images are resized using bilinear interpolation, while masks use nearest-
    neighbor interpolation to preserve discrete label values.

    Args:
        mode:
            Strategy used to determine the target resolution.

            - ``"largest"``: resize to the largest height and width in the batch.
            - ``"smallest"``: resize to the smallest height and width in the batch.
    """

    def __init__(self, mode: Literal["largest", "smallest"] = "largest"):
        if mode not in {"largest", "smallest"}:
            raise ValueError("mode must be 'largest' or 'smallest'")

        self.mode = mode

    def stack(self, batch):

        images = [x["image"] for x in batch]
        masks = [x["mask"] for x in batch]

        for img, mask in zip(images, masks):
            if img.shape[-2:] != mask.shape[-2:]:
                raise RuntimeError(
                    "Image and mask spatial sizes differ: "
                    f"{img.shape[-2:]} vs {mask.shape[-2:]}"
                )

        heights = [img.shape[-2] for img in images]
        widths = [img.shape[-1] for img in images]

        if self.mode == "largest":
            target_h = max(heights)
            target_w = max(widths)
        else:
            target_h = min(heights)
            target_w = min(widths)

        resized_images = []
        resized_masks = []

        for img, mask in zip(images, masks):

            resized_images.append(
                F.interpolate(
                    img.unsqueeze(0),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            )

            resized_masks.append(
                F.interpolate(
                    mask.unsqueeze(0),
                    size=(target_h, target_w),
                    mode="nearest",
                ).squeeze(0)
            )

        return {
            "image": torch.stack(resized_images),
            "mask": torch.stack(resized_masks),
            "label": torch.stack([x["label"] for x in batch]),
        }
