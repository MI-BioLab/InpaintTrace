from typing import Any

from config.experiment_config import ExperimentConfig


def build_model(cfg: ExperimentConfig) -> Any:
    """
    Build the model used for the experiment.
    """
    return cfg.model.model.builder(**cfg.model.model.kwargs)
