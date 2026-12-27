import albumentations as A
import cv2


class RandomResize(A.DualTransform):
    """
    Random resize with mask-aware strict interpolation rules.

    - Samples a random scale factor in a range
    - Applies identical geometric resize to image and mask
    - Uses random interpolation for image
    - Always uses nearest-neighbor for mask (strict label preservation)
    """

    def __init__(
        self,
        scale_range=(0.5, 1.5),
        interpolation_choices=None,
        p=1.0,
    ):
        super().__init__(p=p)

        self.scale_range = scale_range
        self.scale_min, self.scale_max = scale_range

        # safe image interpolations
        self.interpolation_choices = interpolation_choices or [
            cv2.INTER_LINEAR,
            cv2.INTER_CUBIC,
            cv2.INTER_AREA,
            cv2.INTER_LANCZOS4,
        ]

    def get_params_dependent_on_data(self, params, data):
        h, w = data["image"].shape[:2]

        scale = self.py_random.uniform(self.scale_min, self.scale_max)

        new_h = max(1, int(h * scale))
        new_w = max(1, int(w * scale))

        interp = self.py_random.choice(self.interpolation_choices)

        return {
            "scale": scale,
            "new_h": new_h,
            "new_w": new_w,
            "img_interp": interp,
        }

    def apply(self, img, new_h=0, new_w=0, img_interp=cv2.INTER_LINEAR, **params):
        return cv2.resize(img, (new_w, new_h), interpolation=img_interp)

    def apply_to_mask(self, mask, new_h=0, new_w=0, **params):
        return cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    def get_transform_init_args_names(self):
        return ("scale_range", "interpolation_choices")
