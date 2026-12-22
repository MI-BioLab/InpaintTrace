import os
from pathlib import Path
from typing import Optional

import torch
from lightning import Fabric
from lightning.fabric.utilities.seed import seed_everything

from config.experiment_config import ExperimentConfig, SchedulerContext
from data.setup_data import setup_experiment_datasets, setup_train_dataloader
from logger.setup_logger import setup_logger
from logger.log_manager import LogManager
from logger.log_record import LogRecord
from model.setup import build_model
from train.evaluation import EvaluationRunner
from train.setup_model import build_trainer
from train.train_utils import resolve_resume_position
from util.utils import (
    flog,
    save_config,
    save_loss_curve,
    setup_fabric,
)
from util.constants import (
    CHECKPOINT_DEFAULT_PATH,
    LAST_CHECKPOINT_PATH,
    LOSS_GRAPH_PATH,
    TEST_SEED,
)

from window.setup_windows import build_experiment_windows


def main(cfg: ExperimentConfig) -> None:
    # cuBLAS reads this setting when it creates its first workspace.
    if cfg.runtime.accelerator == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    fabric = setup_fabric(cfg.runtime)
    fabric.launch(run_experiment, cfg)


def run_experiment(fabric: Fabric, cfg: ExperimentConfig) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    run_seed = TEST_SEED if cfg.execution.skip_train else cfg.training.seed
    seed_everything(run_seed, verbose=False)
    torch.set_float32_matmul_precision(cfg.runtime.float32_matmul_precision)
    train_window_manager, schedules = build_experiment_windows(cfg)
    window_count = len(train_window_manager)
    for name, windows in schedules.items():
        if len(windows) != window_count:
            unmatched = (
                "Later run windows will skip this dataset."
                if len(windows) < window_count
                else "Extra evaluation windows will be unused."
            )
            flog(
                cfg,
                fabric,
                "warning",
                f"Window count mismatch for evaluation dataset {name!r} "
                f"({len(windows)} evaluation, {window_count} run). {unmatched}",
            )
        schedules[name] = windows[:window_count]

    # save config
    if fabric.is_global_zero:
        save_config(cfg)
    fabric.barrier()

    flog(cfg, fabric, "info", f"Experiment starting: {cfg.experiment_name}")

    flog(cfg, fabric, "info", f"Fabric launched with: {cfg.runtime}")

    # datasets and augmentation
    train_dataset, test_datasets = setup_experiment_datasets(cfg)

    if train_dataset is not None:
        flog(
            cfg,
            fabric,
            "info",
            f"Training dataset: {len(train_dataset)}/{train_dataset.source_size} samples eligible.",
        )
    for name, dataset in test_datasets.items():
        flog(
            cfg,
            fabric,
            "info",
            f"Evaluation dataset {name}: {len(dataset)}/{dataset.source_size} samples eligible.",
        )
    evaluation = EvaluationRunner(cfg, fabric, test_datasets, schedules)

    start_window, start_epoch = resolve_resume_position(cfg, fabric)
    flog(
        cfg,
        fabric,
        "info",
        f"Starting execution from window {start_window}, epoch {start_epoch}",
    )

    # Rank zero writes the experiment logs.
    first_step = (
        start_window
        if cfg.execution.skip_train
        else (start_window * cfg.training.epochs_per_window + start_epoch)
    )
    logger: Optional[LogManager] = (
        setup_logger(cfg, first_step) if fabric.is_global_zero else None
    )

    try:
        model = None
        prepared_model = None

        # window iterations
        for train_window in train_window_manager.iter():
            window_index = train_window["index"]

            # skip windows before the resume position.
            if window_index < start_window:
                flog(
                    cfg,
                    fabric,
                    "info",
                    f"Skipping already completed window {window_index}",
                )
                continue

            # dataloader, redone for each window
            scheduler_context = None
            if train_dataset is not None:
                sampler_generator = torch.Generator().manual_seed(run_seed)
                worker_generator = torch.Generator().manual_seed(
                    (run_seed + fabric.global_rank) % (2**32)
                )
                train_dataloader = setup_train_dataloader(
                    cfg,
                    train_dataset,
                    train_window,
                    fabric,
                    sampler_generator=sampler_generator,
                    worker_generator=worker_generator,
                )
                scheduler_context = SchedulerContext(
                    window_index=window_index,
                    epochs_per_window=cfg.training.epochs_per_window,
                    batches_per_epoch=len(train_dataloader),
                    batch_size_per_rank=train_dataloader.batch_size,
                    world_size=fabric.world_size,
                    gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
                )
            evaluation.prepare_window(window_index)

            # create model if needed (first window or resetting weights)
            if model is None or not cfg.execution.reuse_model_weights:
                flog(
                    cfg,
                    fabric,
                    "info",
                    f"reuilding/resetting model from zero",
                )
                initial_window = (
                    0 if cfg.execution.reuse_model_weights else window_index
                )
                seed_everything((run_seed + initial_window) % (2**32), verbose=False)
                model = build_model(cfg)
                prepared_model = None

            # trainer logic
            trainer = build_trainer(
                cfg,
                fabric=fabric,
                model=model,
                scheduler_context=scheduler_context,
                prepared_model=prepared_model,
            )
            prepared_model = trainer.model

            # Automatic checkpoint restoration.
            automatic_checkpoint_loaded = False
            # This is executed only for the first window that will actually run.
            if window_index == start_window:

                checkpoint_path = None
                restore_optimizer = False
                restore_scheduler = False

                # Resume from the last completed checkpoint.
                if cfg.execution.restart_from_last_completed_checkpoint:

                    checkpoint_path = (
                        Path(cfg.output.result_folder)
                        / cfg.experiment_name
                        / LAST_CHECKPOINT_PATH
                        / "checkpoint.ckpt"
                    )

                    # An incomplete window must restore its complete training state.
                    if start_epoch > 0:
                        restore_optimizer = trainer.optimizer is not None
                        restore_scheduler = trainer.scheduler is not None

                # Resume from the last completed window.
                elif cfg.execution.restart_from_last_window and start_window > 0:

                    checkpoint_path = (
                        Path(cfg.output.result_folder)
                        / cfg.experiment_name
                        / CHECKPOINT_DEFAULT_PATH
                        / f"{start_window - 1:03d}"
                        / "checkpoint.ckpt"
                    )

                # Restore, if a checkpoint is needed.
                restore_model = start_epoch > 0 or cfg.execution.reuse_model_weights
                restore_precision = (
                    trainer.grad_scaler is not None and not cfg.execution.skip_train
                )
                if checkpoint_path is not None and (restore_model or restore_precision):

                    trainer.load_checkpoint(
                        checkpoint_path=checkpoint_path,
                        restore_optimizer=restore_optimizer,
                        restore_scheduler=restore_scheduler,
                        restore_model=restore_model,
                        restore_precision=restore_precision,
                    )
                    automatic_checkpoint_loaded = restore_model

                    flog(
                        cfg,
                        fabric,
                        "info",
                        f"Restored checkpoint: {checkpoint_path}",
                    )

            # A manual checkpoint initializes the window once. A resumed
            # epoch already includes updates made since that initialization.
            checkpoints = cfg.execution.load_checkpoint_in_window
            if (
                window_index < len(checkpoints)
                and checkpoints[window_index] is not None
                and not (
                    automatic_checkpoint_loaded
                    and start_epoch > 0
                    and not cfg.execution.skip_train
                )
            ):

                if automatic_checkpoint_loaded:
                    flog(
                        cfg,
                        fabric,
                        "warning",
                        (
                            f"Both automatic and manual checkpoint loading are enabled "
                            f"for window {window_index}. The manual checkpoint will "
                            f"override the model weights restored from the automatic "
                            f"checkpoint. Optimizer and scheduler states, if restored, "
                            f"will remain unchanged."
                        ),
                    )

                trainer.load_checkpoint(Path(checkpoints[window_index]))
                flog(
                    cfg,
                    fabric,
                    "info",
                    f"loaded checkpoint {checkpoints[window_index]}",
                )

            # window start log
            flog(
                cfg,
                fabric,
                "info",
                f"Executing window: {window_index} of {len(train_window_manager) - 1}",
            )

            # only eval
            if cfg.execution.skip_train:
                flog(cfg, fabric, "info", "Skipping training...")
                records = evaluation.evaluate(trainer, window_index, None, export=True)
                if logger is not None:
                    for record in records:
                        logger.log(record)
            else:  # train and eval
                first_epoch = start_epoch if window_index == start_window else 0
                for epoch in range(first_epoch, cfg.training.epochs_per_window):
                    step = window_index * cfg.training.epochs_per_window + epoch
                    # Lightning also seeds NumPy, which accepts 32-bit seeds.
                    rank_seed = (
                        run_seed + step * fabric.world_size + fabric.global_rank
                    ) % (2**32)
                    # Every rank shards the same permutation. Model randomness and
                    # augmentation have reproducible, rank-local epoch streams.
                    sampler_generator.manual_seed(run_seed + step)
                    seed_everything(rank_seed, verbose=False)
                    train_dataloader.generator.manual_seed(rank_seed)
                    train_dataset.reset_seed(rank_seed)

                    flog(
                        cfg,
                        fabric,
                        "info",
                        f"Doing epoch {epoch} of {cfg.training.epochs_per_window - 1}",
                    )

                    # train
                    train_stats, batch_losses_history = trainer.train_one_epoch(
                        train_dataloader
                    )

                    # log train stats
                    if fabric.is_global_zero:
                        logger.log(
                            LogRecord(
                                split="train",
                                window=window_index,
                                epoch=epoch,
                                step=step,
                                metrics=train_stats,
                            )
                        )
                    flog(cfg, fabric, "info", f"Train data: {train_stats}")

                    # Loss curve graph (global rank zero only).
                    if fabric.is_global_zero:
                        for loss_name, values in batch_losses_history.items():
                            save_loss_curve(
                                losses=values,
                                save_path=(
                                    f"{cfg.output.result_folder}/{cfg.experiment_name}/"
                                    f"{LOSS_GRAPH_PATH}/w{window_index}e{epoch}_{loss_name}.png"
                                ),
                                window=train_window["index"],
                                title=f"{loss_name.replace('_', ' ').title()}",
                            )

                    final_epoch = epoch + 1 == cfg.training.epochs_per_window
                    records = evaluation.evaluate(
                        trainer, window_index, epoch, export=final_epoch
                    )
                    if logger is not None:
                        for record in records:
                            logger.log(record)

                    if final_epoch:
                        trainer.save_checkpoint(
                            checkpoint_path=(
                                Path(cfg.output.result_folder)
                                / cfg.experiment_name
                                / CHECKPOINT_DEFAULT_PATH
                                / f"{window_index:03d}"
                                / "checkpoint.ckpt"
                            )
                        )

                    # saving last completed checkpoint (last trained and evaluated epoch)
                    trainer.save_checkpoint(
                        checkpoint_path=(
                            Path(cfg.output.result_folder)
                            / cfg.experiment_name
                            / LAST_CHECKPOINT_PATH
                            / "checkpoint.ckpt"
                        ),
                        extra_info={"window": window_index, "epoch": epoch},
                    )
    finally:
        if logger is not None:
            logger.close()


if __name__ == "__main__":
    # from experiment.dinov3_test import cfg

    # from experiment.convnextv2_test import cfg

    # from experiment.eval_mvssnet_defacto import cfg
    # from experiment.eval_trufor import cfg
    # from experiment.eval_mesorch import cfg
    # from experiment.eval_mesorch_p import cfg

    # from experiment.train_mvssnet_defacto import cfg
    # from experiment.train_mvssnet_casia import cfg
    from experiment.eval_sparsevit import cfg

    # from experiment.eval_sparsevit_three_datasets import cfg
    # from experiment.eval_sparsevit_datasets_cohorts import cfg

    # from experiment.dinov3_classification import cfg
    # from experiment.dinov3_classification_onecycle import cfg
    # from experiment.dinov3_aigenbench import cfg

    # from experiment.train_mvssnet_casia_experiment import cfg

    # from experiment.sparsevit_test import cfg

    # from experiment.baseline import cfg
    # from experiment.baseline_with_cls import cfg

    # from experiment.TEST import cfg

    main(cfg)


def submitit_main(cfg):
    main(cfg)
