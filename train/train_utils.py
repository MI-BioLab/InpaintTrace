from pathlib import Path
import torch
from lightning.fabric.strategies import DeepSpeedStrategy

from util.constants import CHECKPOINT_DEFAULT_PATH, LAST_CHECKPOINT_PATH
from config.experiment_config import ExperimentConfig


def find_last_completed_window(experiment_name: str, output_folder: str) -> int:
    """
    Search the checkpoint of the experiment to determine next window.

    Args:
        experiment_name (str): the experiment to search.
        output_folder (str): the folder where to search the checkpoint.

    Returns:
            Next window index to execute.

            Examples:
            - no checkpoints -> -1
            - 000 exists -> 0
            - 000,001,002 exist -> 2
    """
    experiment_dir = Path(output_folder) / experiment_name / CHECKPOINT_DEFAULT_PATH

    # experiment does not exist yet
    if not experiment_dir.exists():
        return -1

    completed_windows = []

    for child in experiment_dir.iterdir():

        # skip non-directories
        if not child.is_dir():
            continue

        # folder name must be numeric
        if not child.name.isdigit():
            continue

        checkpoint_path = child / "checkpoint.ckpt"

        # only count valid checkpoints
        if checkpoint_path.exists():
            completed_windows.append(int(child.name))

    if not completed_windows:
        return -1

    return max(completed_windows)


def resolve_resume_position(cfg: ExperimentConfig, fabric) -> tuple[int, int]:
    """
    Determine the first window and epoch that must be executed.

    Returns:
        tuple[int, int]:
            (start_window, start_epoch)
    """

    # Resume from the last completed checkpoint.
    # This takes precedence over restart_from_last_window.
    if cfg.execution.restart_from_last_completed_checkpoint:

        checkpoint_path = (
            Path(cfg.output.result_folder)
            / cfg.experiment_name
            / LAST_CHECKPOINT_PATH
            / "checkpoint.ckpt"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint to restore: {checkpoint_path}")

        if isinstance(fabric.strategy, DeepSpeedStrategy) and checkpoint_path.is_dir():
            # Fabric saves native DeepSpeed checkpoints with tag "checkpoint".
            # Each model shard includes the client state. Read the epoch before
            # building the window-specific engine, without materializing weights.
            shard = next(
                (checkpoint_path / "checkpoint").glob("*model_states.pt"), None
            )
            if shard is None:
                raise FileNotFoundError(
                    f"No DeepSpeed model shard in {checkpoint_path}"
                )
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                checkpoint = torch.load(
                    shard, mmap=True, map_location="meta", weights_only=True
                )
        else:
            checkpoint = fabric.load(str(checkpoint_path))

        try:
            window = int(checkpoint["window"])
            epoch = int(checkpoint["epoch"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid checkpoint metadata: {checkpoint_path}") from exc

        if not 0 <= epoch < cfg.training.epochs_per_window:
            raise ValueError(
                f"Invalid checkpoint epoch {epoch} "
                f"for {cfg.training.epochs_per_window} epochs per window."
            )

        # The window was interrupted: resume from its next epoch.
        if epoch + 1 < cfg.training.epochs_per_window:
            return window, epoch + 1

        # The window was completed: start the next one.
        return window + 1, 0

    # Resume from the last completed window.
    if cfg.execution.restart_from_last_window:

        last_completed_window = find_last_completed_window(
            cfg.experiment_name,
            cfg.output.result_folder,
        )

        return last_completed_window + 1, 0

    # Normal execution.
    return 0, 0
