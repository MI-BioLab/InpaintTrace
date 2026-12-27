import numpy as np
import albumentations as A


class MaskAwareCrop(A.DualTransform):
    """
    Mask-aware random crop with variable size range.

    This transform performs a *joint image + mask crop* that is biased toward
    regions containing foreground pixels in the mask (mask > 0).

    Unlike a standard RandomCrop, this transform:

    - Samples a crop size within a user-defined range (height and width)
    - Selects a random foreground pixel from the mask as an anchor (if present)
    - Computes a valid crop window that guarantees the anchor is inside the crop
    - Falls back to uniform sampling if the mask is empty
    - Applies the same spatial crop to both image and mask (DualTransform)
    - Uses Albumentations internal RNG (`self.py_random`) for full reproducibility

    This ensures that:
    - Every crop is spatially aligned between image and mask
    - Crops are biased toward meaningful (foreground) regions
    - Augmentation is fully deterministic when used with a seeded Compose

    Args:
        crop_size_range (Tuple[int, int]):
            Minimum and maximum crop size.

        p (float):
            Probability of applying the transform.

    Notes:
        - The transform guarantees that at least one foreground pixel (if any exist)
          is included in the crop region.
        - If the mask contains no foreground pixels, the crop location is chosen
          uniformly at random.
    """

    def __init__(self, crop_size_range=(256, 1204), p=1.0):
        super().__init__(p=p)
        self.crop_size_min, self.crop_size_max = crop_size_range
        assert self.crop_size_min <= self.crop_size_max

    def get_params_dependent_on_data(self, params, data):
        image = data["image"]
        mask = data["mask"]

        h, w = image.shape[:2]

        # sample crop size
        crop_size = self.py_random.randint(self.crop_size_min, self.crop_size_max)
        crop_size = min(crop_size, h, w)

        # find mask pixels
        ys, xs = np.where(mask > 0)

        if len(xs) == 0:
            return {
                "x_min": self.py_random.randint(0, w - crop_size),
                "y_min": self.py_random.randint(0, h - crop_size),
                "crop_size": crop_size,
            }
        else:
            idx = self.py_random.randint(0, len(xs) - 1)
            cy, cx = ys[idx], xs[idx]

            # compute valid crop bounds
            y_min = max(0, cy - crop_size + 1)
            y_max = min(cy, h - crop_size)

            x_min = max(0, cx - crop_size + 1)
            x_max = min(cx, w - crop_size)

            # fallback
            if y_max < y_min:
                y_min = y_max = max(0, h - crop_size)
            if x_max < x_min:
                x_min = x_max = max(0, w - crop_size)

            y1 = self.py_random.randint(y_min, y_max)
            x1 = self.py_random.randint(x_min, x_max)

            return {
                "x_min": x1,
                "y_min": y1,
                "crop_size": crop_size,
            }

    def apply(self, img, x_min=0, y_min=0, crop_size=0, **params):
        return img[y_min : y_min + crop_size, x_min : x_min + crop_size]

    def apply_to_mask(self, mask, x_min=0, y_min=0, crop_size=0, **params):
        return mask[y_min : y_min + crop_size, x_min : x_min + crop_size]

    def get_transform_init_args_names(self):
        return ("crop_size_min", "crop_size_max")
