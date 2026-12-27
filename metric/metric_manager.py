from dataclasses import dataclass
from functools import partial
from typing import Callable, Dict, Any, Tuple
import torch
from torch import Tensor
from torch import distributed as dist
from torchmetrics import Metric


def _metric_can_sync(distributed_available: Callable[[], bool], process_group) -> bool:
    if not distributed_available():
        return False
    if dist.is_available() and dist.is_initialized():
        # A one-rank group has no metric state to collect. In particular, a
        # CUDA DDP group cannot gather the CPU metrics used by one-rank runs.
        return dist.get_world_size(group=process_group) > 1
    return True  # Preserve custom synchronization outside torch.distributed.


@dataclass
class MetricEntry:
    metric: Any
    input_key: str
    transform: Callable[[Tensor, Tensor], Tuple[Tensor, Tensor]]


class MetricManager:
    """
    Central registry for all metrics.

    Responsibilities:
    - hold metrics
    - reset between epochs/windows
    - update per batch
    - compute final values
    """

    def __init__(self, device) -> None:
        self.metrics: Dict[str, MetricEntry] = {}
        self.device = device

    def add(
        self,
        name: str,
        metric: Any,
        input_key: str = "probabilities",
        transform: Callable[
            [Tensor, Tensor], Tuple[Tensor, Tensor]
        ] = lambda preds, targets: (preds, targets),
    ) -> None:
        """
        Register a metric.

        Args:
            name (str): metric name
            metric: metric instance (TorchMetrics or custom wrapper)
            input_key (str): define if the metric uses logits, probabilities or predictions (or else).
            transform (Callable): transformation to preds and target before updating the metric.
        """
        metric = metric.to(self.device)
        if isinstance(metric, Metric):
            metric.distributed_available_fn = partial(
                _metric_can_sync, metric.distributed_available_fn, metric.process_group
            )
        self.metrics[name] = MetricEntry(
            metric=metric,
            input_key=input_key,
            transform=transform,
        )

    def reset(self) -> None:
        """Reset all metrics."""
        for entry in self.metrics.values():
            entry.metric.reset()

    def update(
        self,
        metric_inputs: dict,
        targets: torch.Tensor,
        *,
        names: tuple[str, ...] | None = None,
    ) -> None:
        """
        Update all metrics with batch data.

        Args:
            metric_inputs: dict of model predictions and logits
            targets: ground truth
            names: Update only these metrics when provided.
        """

        for name, entry in self.metrics.items():
            if names is not None and name not in names:
                continue
            values = metric_inputs[entry.input_key].detach().to(self.device)
            targets = targets.detach().to(self.device)
            values_, targets_ = entry.transform(values, targets)
            entry.metric.update(values_, targets_)

    def compute(self) -> Dict[str, float]:
        """
        Compute final metric values.

        Returns:
            Dict[str, Any]: Computed metrics
        """
        return {
            name: float(entry.metric.compute().item())
            for name, entry in self.metrics.items()
        }
