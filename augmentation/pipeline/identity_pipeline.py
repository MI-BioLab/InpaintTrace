from typing import Dict, List, Tuple
import numpy as np
from torch import Tensor

from augmentation.pipeline.base_pipeline import ImageMaskPipeline


class IdentityPipeline(ImageMaskPipeline):
    """
    Simple identity pipeline. Works for only image, only mask and both.
    """

    def reset_seed(self, seed: int) -> None:
        pass

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        _: str,
    ) -> Tuple[Tensor, Tensor, List[Dict]]:

        img = self._image_to_tensor(image) if image is not None else None
        msk = self._mask_to_tensor(mask) if mask is not None else None

        return (img, msk, [])
