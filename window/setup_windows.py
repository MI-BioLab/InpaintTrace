import re
from pathlib import PureWindowsPath

from config.experiment_config import ExperimentConfig
from window.window import Window
from window.window_manager import WindowManager


def build_experiment_windows(
    cfg: ExperimentConfig,
) -> tuple[WindowManager, dict[str, list[dict]]]:
    """Build the run windows and each evaluation dataset's own window list."""
    if not cfg.test_datasets:
        raise ValueError("Configure at least one evaluation dataset.")

    training = cfg.train_dataset

    execution = cfg.execution
    if (
        execution.skip_train
        and not execution.restart_from_last_window
        and not execution.restart_from_last_completed_checkpoint
    ):
        steps = max(1, len(execution.load_checkpoint_in_window))
        run_windows = WindowManager([Window(f"w{index}", []) for index in range(steps)])
    else:
        if training is None:
            raise ValueError("Training or automatic resume requires train_dataset.")
        strategy = training.window_strategy.builder(**training.window_strategy.kwargs)
        run_windows = WindowManager(strategy.build(training.timeline))

    if not len(run_windows):
        raise ValueError("The experiment has no run windows.")

    schedules = {}
    seen_names = set()
    for spec in cfg.test_datasets:
        name = spec.name
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name)
            or PureWindowsPath(name).is_reserved()
        ):
            raise ValueError(f"Invalid evaluation dataset name {name!r}.")
        if name.casefold() in seen_names:
            raise ValueError(f"Duplicate evaluation dataset name {name!r}.")
        seen_names.add(name.casefold())

        strategy = spec.window_strategy.builder(**spec.window_strategy.kwargs)
        schedules[name] = list(WindowManager(strategy.build(spec.timeline)).iter())

    return run_windows, schedules
