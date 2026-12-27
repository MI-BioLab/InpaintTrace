import albumentations as A

from augmentation.transform.jpeg_compression import ExactRandomJPEG
from augmentation.transform.random_resize import RandomResize


def build_identity_transform() -> A.ReplayCompose:
    """
    Identity transform.
    """
    return A.ReplayCompose([A.NoOp(p=1.0)])


def build_image_only_transform_1() -> A.ReplayCompose:
    """
    Build image-only augmentations part 1.

    Returns:
        A.ReplayCompose
    """
    transform = A.ReplayCompose(
        [
            A.ToGray(p=0.1),
            ExactRandomJPEG((50, 100), p=0.5),
            A.GaussNoise(std_range=(0.015, 0.075), p=0.3),
            ExactRandomJPEG((50, 100), p=0.2),
        ]
    )
    return transform


def build_joint_transform_1() -> A.ReplayCompose:
    """
    Build joint image + mask transformations part 1.

    These must preserve spatial alignment between mask and image.

    Returns:
        A.ReplayCompose
    """
    transform = A.ReplayCompose([RandomResize()])  # MaskAwareCrop((256, 512), p=0.25),
    return transform


def build_image_only_transform_2() -> A.Compose:
    """
    Build image-only augmentations part 2.

    Returns:
        A.ReplayCompose
    """
    transform = A.ReplayCompose(
        [
            ExactRandomJPEG((50, 100), p=0.1),
        ]
    )
    return transform


def build_joint_transform_2() -> A.Compose:
    """
    Build joint image + mask transformations part 2.

    These must preserve spatial alignment between mask and image.

    Returns:
        A.ReplayCompose
    """
    transform = A.ReplayCompose(
        [
            A.RandomRotate90(p=1.0),
            A.HorizontalFlip(p=0.5),
        ]
    )
    return transform


def build_joint_resize(resize_h=256, resize_w=256):
    """
    Resize transform.
    """
    transform = A.ReplayCompose(
        [
            A.Resize(resize_h, resize_w),
        ]
    )
    return transform


# for ablation study


def build_image_only_transform_jpeg(
    quality: int = 75,
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Apply JPEG compression at a fixed quality.

    Args:
        quality: JPEG quality, between 1 and 100.
        p: Probability of applying the transform.
    """
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    return A.ReplayCompose(
        [
            A.ImageCompression(
                compression_type="jpeg",
                quality_range=(quality, quality),
                p=p,
            )
        ]
    )


def build_image_only_transform_webp(
    quality: int = 75,
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Apply WebP compression at a fixed quality.

    Args:
        quality: WebP quality, between 1 and 100.
        p: Probability of applying the transform.
    """
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    return A.ReplayCompose(
        [
            A.ImageCompression(
                compression_type="webp",
                quality_range=(quality, quality),
                p=p,
            )
        ]
    )


def build_image_only_transform_gaussian_noise(
    std_range: tuple[float, float] = (0.015, 0.075),
    mean_range: tuple[float, float] = (0.0, 0.0),
    per_channel: bool = False,
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Apply Gaussian noise.

    Args:
        std_range: Noise standard deviation range.
        mean_range: Noise mean range.
        per_channel: Whether to sample noise independently per channel.
        p: Probability of applying the transform.
    """
    return A.ReplayCompose(
        [
            A.GaussNoise(
                std_range=std_range,
                mean_range=mean_range,
                per_channel=per_channel,
                p=p,
            )
        ]
    )


def build_image_only_transform_grayscale(
    method: str = "weighted_average",
    num_output_channels: int = 3,
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Convert an image to grayscale.

    Args:
        method: Grayscale conversion method.
        num_output_channels: Number of output channels.
        p: Probability of applying the transform.
    """
    return A.ReplayCompose(
        [
            A.ToGray(
                method=method,
                num_output_channels=num_output_channels,
                p=p,
            )
        ]
    )


def build_image_only_transform_downscale(
    scale_range: tuple[float, float] = (0.5, 0.9),
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Downscale and upscale an image to simulate resolution degradation.
    """
    return A.ReplayCompose(
        [
            A.Downscale(
                scale_range=scale_range,
                p=p,
            )
        ]
    )


def build_image_only_transform_gaussian_blur(
    blur_limit: tuple[int, int] = (3, 7),
    sigma_limit: tuple[float, float] = (0.2, 0.6),
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Apply Gaussian blur.
    """
    return A.ReplayCompose(
        [
            A.GaussianBlur(
                blur_limit=blur_limit,
                sigma_limit=sigma_limit,
                p=p,
            )
        ]
    )


def build_image_only_transform_brightness_contrast(
    brightness_limit: float = 0.05,
    contrast_limit: float = 0.05,
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Apply brightness and contrast changes.
    """
    return A.ReplayCompose(
        [
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=p,
            )
        ]
    )


def build_image_only_transform_iso_noise(
    color_shift: tuple[float, float] = (0.005, 0.015),
    intensity: tuple[float, float] = (0.05, 0.15),
    p: float = 1.0,
) -> A.ReplayCompose:
    """
    Apply camera-like ISO noise.
    """
    return A.ReplayCompose(
        [
            A.ISONoise(
                color_shift=color_shift,
                intensity=intensity,
                p=p,
            )
        ]
    )
