from lightning import Fabric
from lightning.fabric.strategies import DeepSpeedStrategy
import torch

from config.experiment_config import (
    ExperimentConfig,
    SchedulerConfig,
    SchedulerContext,
)
from metric.metric_manager import MetricManager
from metric.metric_preset import (
    classification_metric_preset,
    segmentation_metric_preset,
)
from model.benchmark_model import BenchmarkModel
from train.trainer import Trainer


def build_trainer(
    cfg: ExperimentConfig,
    fabric: Fabric,
    model: BenchmarkModel,
    steps_per_epoch: int = 0,
    *,
    prepared_model: torch.nn.Module | None = None,
    scheduler_context: SchedulerContext | None = None,
) -> Trainer:

    if not isinstance(model, BenchmarkModel):
        raise TypeError("Model must inherit from BenchmarkModel")

    optimizer = None
    scheduler = None
    if not cfg.execution.skip_train and isinstance(fabric.strategy, DeepSpeedStrategy):
        # DeepSpeed binds the model and optimizer to the same engine.
        optimizer = cfg.model.optimizer.builder(
            model.parameters(), **cfg.model.optimizer.kwargs
        )
        prepared_model, optimizer = fabric.setup(model, optimizer)
    else:
        if prepared_model is None:
            prepared_model = fabric.setup_module(model)
        if not cfg.execution.skip_train:
            optimizer = cfg.model.optimizer.builder(
                prepared_model.parameters(), **cfg.model.optimizer.kwargs
            )
            optimizer = fabric.setup_optimizers(optimizer)

    if optimizer is not None and cfg.model.scheduler is not None:
        if scheduler_context is not None:
            steps_per_epoch = scheduler_context.optimizer_updates_per_epoch
        scheduler = build_scheduler(
            cfg.model.scheduler,
            optimizer,
            steps_per_epoch,
            cfg.training.epochs_per_window,
            context=scheduler_context,
        )

    seg_threshold = cfg.training.segmentation_threshold
    cls_threshold = cfg.training.classification_threshold
    metric_device = fabric.device if fabric.world_size > 1 else "cpu"
    seg_metric_manager = MetricManager(metric_device)
    segmentation_metric_preset(seg_metric_manager, seg_threshold)
    cls_metric_manager = MetricManager(metric_device)
    classification_metric_preset(cls_metric_manager, cls_threshold)

    trainer = Trainer(
        cfg=cfg,
        fabric=fabric,
        model=prepared_model,
        optimizer=optimizer,
        seg_metric_manager=seg_metric_manager,
        cls_metric_manager=cls_metric_manager,
        scheduler=scheduler,
        scheduler_step_on=cfg.model.scheduler.step_on if scheduler else None,
        seg_threshold=seg_threshold,
        cls_threshold=cls_threshold,
    )

    return trainer


def build_scheduler(
    scheduler_cfg: SchedulerConfig,
    optimizer,
    steps_per_epoch,
    num_epochs,
    *,
    context: SchedulerContext | None = None,
):

    kwargs = dict(scheduler_cfg.scheduler.kwargs)
    builder = scheduler_cfg.scheduler.builder

    if scheduler_cfg.resolve_kwargs is not None:
        if context is None:
            raise ValueError(
                "A scheduler argument resolver requires a SchedulerContext."
            )
        kwargs = {**scheduler_cfg.resolve_kwargs(context), **kwargs}
        return builder(optimizer, **kwargs)

    # CosineAnnealingLR
    if builder is torch.optim.lr_scheduler.CosineAnnealingLR:
        if kwargs.get("T_max", None) is None:
            if scheduler_cfg.step_on in ("batch", "optimizer_step"):
                kwargs["T_max"] = steps_per_epoch * num_epochs
            else:
                kwargs["T_max"] = num_epochs

    # OneCycleLR
    elif builder is torch.optim.lr_scheduler.OneCycleLR:
        kwargs["epochs"] = num_epochs
        kwargs["steps_per_epoch"] = steps_per_epoch

    return builder(optimizer, **kwargs)
