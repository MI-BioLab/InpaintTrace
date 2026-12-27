from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from hashlib import sha256
from inspect import isfunction
from os import fsencode, name as os_name
from pathlib import Path
from typing import Literal, List, Any, Dict
from lightning import Fabric
import yaml
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import numpy as np

from config.experiment_config import ExperimentConfig, RuntimeConfig
from util.constants import DROP_PARAM_KEYS


def flog(
    cfg: ExperimentConfig,
    fabric: Fabric,
    key: Literal["info", "warning", "progress", "debug"],
    *args,
    **kwargs,
):
    """Print enabled messages on global rank zero."""
    if fabric.is_global_zero and key in cfg.verbosity:
        fabric.print(*args, **kwargs)


def create_progress_bar(
    enabled: bool,
    iterable,
    **kwargs,
):
    if enabled:
        return tqdm(iterable, **kwargs)

    return iterable


def setup_fabric(runtime_cfg: RuntimeConfig) -> Fabric:
    """
    Create Lightning Fabric.
        Args:
            runtime_cfg (RuntimeConfig): Fabric configuration.
    """

    return Fabric(
        accelerator=runtime_cfg.accelerator,
        devices=runtime_cfg.devices,
        strategy=runtime_cfg.strategy,
        precision=runtime_cfg.precision,
    )


def save_loss_curve(
    losses: List[float],
    save_path: str,
    window: int,
    title: str = None,
) -> None:
    """
    Save loss curve from batch losses.

    Args:
        losses: list of batch losses.
        save_path: output image path.
        window: the window index.
        title: plot title.
    """
    if title is None:
        title = f"Training Loss window {window}"

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))

    plt.plot(
        range(1, len(losses) + 1),
        losses,
    )

    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.title(title)

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def serialize(obj):
    if is_dataclass(obj):
        return serialize(asdict(obj))

    if isinstance(obj, Mapping):
        return {k: serialize(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [serialize(v) for v in obj]

    if isinstance(obj, set):
        return sorted(serialize(v) for v in obj)

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, type) or isfunction(obj):
        return f"{obj.__module__}.{obj.__qualname__}"

    # Primitive YAML types
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj

    # Fallback for arbitrary objects (Compose, nn.Module, transforms...)
    return repr(obj)


def save_config(cfg: ExperimentConfig):
    """
    Save the experiment config.
    """
    save_path = Path(cfg.output.result_folder) / cfg.experiment_name / "config.yaml"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_dict = serialize(cfg)

    with open(save_path, "w") as f:
        yaml.safe_dump(
            cfg_dict,
            f,
            sort_keys=False,
        )


def _to_serializable(value: Any) -> Any:
    """Convert NumPy/Python values to YAML/JSON-friendly values."""

    if isinstance(value, dict):
        return {str(k): _to_serializable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_serializable(v) for v in value]

    if isinstance(value, np.ndarray):
        # Do not serialize large runtime arrays.
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def compact_replay(replay: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract a lightweight, human/machine-readable augmentation record
    from an Albumentations ReplayCompose replay dictionary.

    This is NOT suitable for exact replay.
    """

    def compact_transform(transform: Dict[str, Any]) -> Dict[str, Any]:
        name = transform["__class_fullname__"].split(".")[-1]

        record = {
            "name": name,
            "applied": bool(transform.get("applied", False)),
        }

        params = transform.get("params")

        if params is not None:
            clean_params = {}

            for key, value in params.items():
                if key in DROP_PARAM_KEYS:
                    continue

                value = _to_serializable(value)

                if value is not None:
                    clean_params[key] = value

            if clean_params:
                record["params"] = clean_params

        if "transforms" in transform:
            record["transforms"] = [
                compact_transform(t) for t in transform["transforms"]
            ]

        return record

    return {
        "name": "ReplayCompose",
        "applied": bool(replay.get("applied", False)),
        "transforms": [compact_transform(t) for t in replay.get("transforms", [])],
    }


def _to_builtin(value: Any) -> Any:
    """
    Convert common NumPy/Python container types into YAML/JSON-safe types.
    """
    if isinstance(value, dict):
        return {str(k): _to_builtin(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    return value


def _filename_units(value: str) -> int:
    if os_name == "nt":
        return len(value.encode("utf-16-le", errors="surrogatepass")) // 2
    return len(fsencode(value))


def prediction_stem_budget(*suffix_paths: Path) -> int:
    """Return the common stem budget for output paths ending in their file suffixes."""
    budget = min(255 - _filename_units(path.name) for path in suffix_paths)
    if os_name == "nt":
        # MAX_PATH includes the terminating NUL.
        budget = min(
            budget,
            min(259 - _filename_units(str(path.absolute())) for path in suffix_paths),
        )
    return budget


def prediction_file_stems(image_id: str, suffix: str, budget: int) -> tuple[str, str]:
    """Return the original and bounded stems, preserving the sample suffix."""
    image_stem = Path(image_id.replace("\\", "_").replace("/", "_")).stem
    original = f"{image_stem}{suffix}"
    if _filename_units(original) <= budget:
        return original, original

    digest = sha256(image_id.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    tail = f"_{digest}{suffix}"
    prefix_budget = budget - _filename_units(tail)
    if prefix_budget < 0:
        raise ValueError(
            "Prediction export path is too deep. Use a shorter result_folder."
        )
    prefix = image_stem[:prefix_budget]
    while _filename_units(prefix) > prefix_budget:
        prefix = prefix[:-1]
    return original, f"{prefix}{tail}"


def save_augmentation_yaml(
    path: Path,
    *,
    image_id: str,
    generator: str,
    augmentation: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "image_id": image_id,
        "generator": generator,
        "augmentation": _to_builtin(augmentation),
    }

    with path.open("w") as f:
        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
        )
