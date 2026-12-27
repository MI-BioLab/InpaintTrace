from pathlib import Path

from config.experiment_config import ExperimentConfig
from logger.csv_logger import CSVLogger
from logger.log_manager import LogManager
from logger.tensorboard_logger import TensorBoardLogger
from util.constants import (
    CSV_LOG_DEFAULT_PATH,
    EVALUATION_DEFAULT_PATH,
    TENSORBOARD_DEFAULT_PATH,
)


def setup_logger(cfg: ExperimentConfig, first_step: int = 0) -> LogManager:

    run_dir = Path(cfg.output.result_folder) / cfg.experiment_name
    log_dir = run_dir / CSV_LOG_DEFAULT_PATH

    tb_logger = TensorBoardLogger(
        str(run_dir / TENSORBOARD_DEFAULT_PATH),
        purge_step=first_step,
    )

    train_csv_logger = CSVLogger(
        log_dir / "train.csv",
        splits={"train"},
    )

    loggers = [tb_logger, train_csv_logger]
    for spec in cfg.test_datasets:
        evaluation_dir = run_dir / EVALUATION_DEFAULT_PATH / spec.name
        loggers.append(
            CSVLogger(
                evaluation_dir / CSV_LOG_DEFAULT_PATH / "eval.csv",
                splits={"eval"},
                evaluation_dataset=spec.name,
            )
        )
    return LogManager(loggers)
