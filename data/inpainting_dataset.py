from copy import deepcopy
from typing import Any, Dict, Optional, Union
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets import Dataset as HFDataset

from augmentation.transform.augmentation_transforms import (
    build_image_only_transform_1,
    build_image_only_transform_2,
    build_joint_transform_1,
    build_image_only_transform_gaussian_noise,
)
from augmentation.pipeline.base_pipeline import (
    ImageMaskPipeline,
    ImageOnlyPipeline,
)
from augmentation.pipeline.inpaint_augmentation_pipeline import (
    InpaintAugmentationPipeline,
)
from augmentation.pipeline.identity_pipeline import IdentityPipeline

EVAL_PREPROCESSING_PIPELINE = InpaintAugmentationPipeline(
    image_only_transforms=[
        build_image_only_transform_1(),
        build_image_only_transform_2(),
    ],
    joint_transforms=build_joint_transform_1(),
)

ABLATION_PIPELINE = InpaintAugmentationPipeline(
    image_only_transforms=[
        build_image_only_transform_gaussian_noise(std_range=(0.2, 0.44)),
    ],
    joint_transforms=[],
)


class InpaintingDataset(Dataset):
    """
    PyTorch dataset wrapper for Hugging Face datasets.

    Converts images and masks to tensors, applies preprocessing, and exposes
    generator labels for window filtering.
    """

    def __init__(
        self,
        hf_dataset: HFDataset,
        pipeline: Optional[Union[ImageMaskPipeline, ImageOnlyPipeline]],
        is_test_dataset: bool = False,
        *,
        source_indices: list[int] | None = None,
    ) -> None:
        """
        Args:
            hf_dataset (HFDataset): Hugging Face dataset split.
            pipeline: Training augmentation pipeline. Use None for tensor conversion only.
            is_test_dataset: Use the benchmark's evaluation preprocessing when True.
            source_indices: Selected row indices in the original split, in order.
        """
        self.source_size = len(hf_dataset)
        self._source_indices = source_indices
        self.dataset = (
            hf_dataset if source_indices is None else hf_dataset.select(source_indices)
        )
        self.pipeline = pipeline
        self.identity_pipeline = IdentityPipeline()
        self.is_test_dataset = is_test_dataset
        self._default_testing_pipeline = (
            deepcopy(EVAL_PREPROCESSING_PIPELINE) if is_test_dataset else None
        )
        self._generators: list[str] | None = None

    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.dataset)

    def get_generator(self, idx: int) -> str:
        """
        Read the generator label from the Hugging Face row.

        Args:
            idx (int): Sample index.

        Returns:
            str: Generator name.
        """

        if self._generators is None:
            self._generators = list(self.dataset["generator"])
        return self._generators[idx]

    def _decode_image(self, img: Any) -> np.ndarray:
        """
        Decode image into numpy array.

        Args:
            img (Any): HF image object.

        Returns:
            np.ndarray: Image (H, W, C).
        """
        img = img.convert("RGB")
        return np.array(img)

    def _decode_mask(self, mask: Any) -> np.ndarray:
        """
        Decode mask into numpy array.

        Args:
            mask (Any): HF mask object.

        Returns:
            np.ndarray: Mask (H, W).
        """
        mask = mask.convert("L")
        return np.array(mask)

    def reset_seed(self, seed: int) -> None:
        """Reset the augmentation pipelines' random sequences."""
        if self.pipeline is not None:
            self.pipeline.reset_seed(seed)
        self.identity_pipeline.reset_seed(seed)
        if self._default_testing_pipeline is not None:
            self.reset_evaluation_seed(seed)

    def reset_evaluation_seed(self, seed: int) -> None:
        """Reset the evaluation stream for this dataset or its worker copy."""
        if self._default_testing_pipeline is None:
            raise ValueError("Evaluation preprocessing requires a test dataset.")
        self._default_testing_pipeline.reset_seed(seed)

    def __getitem__(self, idx: int) -> Dict:
        """
        Retrieve dataset sample and apply augmentation.

        Returns:
            Dict: augmented sample.
        """
        sample = self.dataset[idx]

        image = self._decode_image(sample["image"])
        mask = self._decode_mask(sample["mask"])

        if self.is_test_dataset:  # test
            image_tensor, mask_tensor, augmentation = self._default_testing_pipeline(
                image, mask, sample["image_id"]
            )
            orig_h, orig_w = image_tensor.shape[-2:]

        else:  # train
            orig_h, orig_w = image.shape[:2]
            if self.pipeline is None:
                image_tensor, mask_tensor, augmentation = self.identity_pipeline(
                    image, mask, sample["image_id"]
                )
            elif isinstance(self.pipeline, ImageOnlyPipeline):
                image_tensor, augmentation = self.pipeline(image, sample["image_id"])
                _, mask_tensor, _ = self.identity_pipeline(
                    None, mask, sample["image_id"]
                )
            elif isinstance(self.pipeline, ImageMaskPipeline):
                image_tensor, mask_tensor, augmentation = self.pipeline(
                    image, mask, sample["image_id"]
                )
            else:
                raise TypeError(
                    "Dataset require an ImageOnlyPipeline or ImageMaskPipeline"
                )

        if image_tensor.shape[-2:] != mask_tensor.shape[-2:]:
            raise RuntimeError(
                f"Image and mask spatial sizes differ after augmentation pipeline: "
                f"image={image_tensor.shape[-2:]}, mask={mask_tensor.shape[-2:]}, "
                f"image_id={sample['image_id']}"
            )

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(sample["label"], dtype=torch.float32),
            "generator": sample["generator"],
            "origin_dataset": sample["origin_dataset"],
            "image_id": sample["image_id"],
            "original_height": orig_h,
            "original_width": orig_w,
            "augmentation": augmentation,
            "index": idx if self._source_indices is None else self._source_indices[idx],
        }
