import albumentations as A
import numpy as np
import cv2
from PIL import Image
import io


def cv2_jpg(img, compress_val):
    img_cv2 = img[:, :, ::-1]
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), compress_val]
    _, encimg = cv2.imencode(".jpg", img_cv2, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return decimg[:, :, ::-1]


def pil_jpg(img, compress_val):
    out = io.BytesIO()
    Image.fromarray(img).save(out, format="JPEG", quality=compress_val)
    out.seek(0)
    img = np.array(Image.open(out).convert("RGB"))
    return img


method_dict = {
    "cv2": cv2_jpg,
    "pil": pil_jpg,
}


class ExactRandomJPEG(A.ImageOnlyTransform):
    """
    Apply a JPEG compression/decompression cycle with a randomly selected
    quality factor.

    The transform randomly selects one of two JPEG encoders (OpenCV or Pillow)
    and compresses the input image using a randomly sampled quality value.
    The compressed image is then decoded and returned, simulating JPEG
    compression artifacts.
    """

    def __init__(self, quality_range=(30, 101), p=0.5):
        """
        Initialize the JPEG augmentation.

        Args:
            quality_range:
                Inclusive range from which the JPEG quality factor is sampled.

            p:
                Probability of applying the transform.
        """
        super().__init__(p=p)
        self.quality_range = quality_range
        self.qmin, self.qmax = quality_range
        self.methods = ["cv2", "pil"]

    def get_params_dependent_on_data(self, params, data):
        quality = self.py_random.randint(self.qmin, self.qmax)
        method = self.py_random.choice(self.methods)
        return {
            "method": method,
            "quality": quality,
        }

    def apply(self, img, method, quality, **params):
        return method_dict[method](img, quality)

    def get_transform_init_args_names(self):
        return ("quality_range",)
