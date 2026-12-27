from collections import defaultdict
import csv
from itertools import islice
from typing import List, Optional, Dict, Tuple, Any

from pathlib import Path
import numpy as np
from lightning import Fabric
from lightning.fabric.plugins.precision import MixedPrecision
from lightning.fabric.strategies import DeepSpeedStrategy
from tqdm.std import tqdm as tqdm_type
from config.experiment_config import ExperimentConfig, SchedulerStep
from metric.metric_manager import MetricManager
from model.benchmark_model import LossOutput, ModelOutput
import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from torch.optim.lr_scheduler import _LRScheduler
from torchvision.utils import save_image

from util.utils import (
    create_progress_bar,
    flog,
    prediction_file_stems,
    prediction_stem_budget,
    save_augmentation_yaml,
)
from util.constants import (
    MASK_DEFAULT_PATH,
    NP_MASK_DEFAULT_PATH,
    AUGMENTATION_DEFAULT_PATH,
)


class Trainer:
    """
    Trainer class handling training and evaluation loops.

    This class is model-agnostic and works with any PyTorch model.
    """

    def __init__(
        self,
        cfg: ExperimentConfig,
        fabric: Fabric,
        model: nn.Module,
        optimizer: Optional[optim.Optimizer],
        seg_metric_manager: Optional[MetricManager] = None,
        cls_metric_manager: Optional[MetricManager] = None,
        scheduler: Optional[_LRScheduler] = None,
        scheduler_step_on: Optional[SchedulerStep] = None,
        seg_threshold: float = 0.5,
        cls_threshold: float = 0.5,
    ) -> None:
        """
        Args:
            fabric (Fabric): Fabric.
            model (nn.Module): Benchmark model prepared by Fabric.
            optimizer (Optional[Optimizer]): Optimizer for training windows.
            seg_metric_manager (Optional[MetricManager]): handle metrics for segmentation.
            cls_metric_manager (Optional[MetricManager]): handle metrics for classification.
            scheduler (Optional[_LRScheduler]): Learning rate scheduler.
            scheduler_step_on: Step after an optimizer update or at the end of each epoch.
        """
        self.cfg = cfg
        self.fabric = fabric
        self.model = model
        self.optimizer = optimizer
        self.seg_metric_manager = seg_metric_manager
        self.cls_metric_manager = cls_metric_manager
        self.scheduler = scheduler
        self.scheduler_step_on = scheduler_step_on
        self.seg_threshold = seg_threshold
        self.cls_threshold = cls_threshold
        self.gradient_accumulation_steps = cfg.training.gradient_accumulation_steps
        precision = fabric.strategy.precision
        self.grad_scaler = (
            precision.scaler if isinstance(precision, MixedPrecision) else None
        )

    def _metric_update(self, batch, seg_output, cls_output):

        if (
            self.seg_metric_manager is not None
            and seg_output["logits"] is not None
            and seg_output["probabilities"] is not None
        ):
            self.seg_metric_manager.update(
                metric_inputs=seg_output,
                targets=batch["mask"],
            )

        if (
            self.cls_metric_manager is not None
            and cls_output["logits"] is not None
            and cls_output["probabilities"] is not None
        ):

            logits = cls_output["logits"]
            probabilities = cls_output["probabilities"]

            # Validate binary classification logits.
            if logits.ndim == 2 and logits.shape[1] == 1:
                logits = logits.squeeze(1)

            elif logits.ndim == 2 and logits.shape[1] == 2:
                pass

            elif logits.ndim != 1:
                raise ValueError(
                    "Binary classification expects logits of shape "
                    f"(B,), (B,1), or (B,2), got {tuple(logits.shape)}."
                )

            # Validate positive-class probabilities.
            if probabilities.ndim == 2 and probabilities.shape[1] == 1:
                probabilities = probabilities.squeeze(1)

            if probabilities.ndim != 1:
                raise ValueError(
                    "Binary classification probabilities must have shape (B,) "
                    f"or (B,1), got {tuple(probabilities.shape)}."
                )

            targets = batch["label"].reshape(-1).long()

            if probabilities.shape != targets.shape:
                raise ValueError(
                    "Classification probabilities and targets have incompatible "
                    f"shapes: {tuple(probabilities.shape)} vs "
                    f"{tuple(targets.shape)}."
                )

            if not torch.isfinite(probabilities).all():
                raise ValueError(
                    "Classification probabilities contain non-finite values."
                )

            if torch.any((probabilities < 0) | (probabilities > 1)):
                raise ValueError("Classification probabilities must be in [0, 1].")

            self.cls_metric_manager.update(
                metric_inputs={
                    "probabilities": probabilities,
                },
                targets=targets,
            )

    def _validate_model_output(
        self,
        output: ModelOutput,
        batch: dict,
    ):
        """
        Validate that model outputs are compatible with the benchmark format.
        """

        # segmentation is mandatory
        assert (
            output.segmentation_logits is not None
        ), "Model must return segmentation_logits"

        assert output.segmentation_logits.shape == batch["mask"].shape, (
            f"Segmentation logits shape mismatch: "
            f"{output.segmentation_logits.shape} vs {batch['mask'].shape}"
        )

        # prediction used for visualization
        assert output.segmentation_probabilities.shape == batch["mask"].shape, (
            f"Segmentation prediction shape mismatch: "
            f"{output.segmentation_probabilities.shape} vs {batch['mask'].shape}"
        )

        # classification is optional
        if output.classification_logits is not None:

            cls_logits = output.classification_logits

            assert cls_logits.shape[0] == batch["label"].shape[0], (
                f"Classification logits batch mismatch: "
                f"{cls_logits.shape[0]} vs {batch['label'].shape[0]}"
            )

        if output.classification_probabilities is not None:

            assert (
                output.classification_probabilities.shape[0] == batch["label"].shape[0]
            ), "Classification prediction batch mismatch"

    def _save_classification_csv(
        self,
        rows: List[Dict[str, Any]],
        save_path: Optional[Path],
    ) -> None:
        if save_path is None:
            return

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        rank = self.fabric.global_rank
        world_size = self.fabric.world_size

        fieldnames = [
            "rank",
            "image_id",
            "counter",
            "generator",
            "label",
            "logit",
            "probability",
            "prediction",
        ]

        # Each process writes to its own temporary file.
        rank_csv_path = save_path.with_name(
            f"{save_path.stem}.rank{rank:04d}.tmp{save_path.suffix}"
        )

        with rank_csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                delimiter=";",
            )
            writer.writeheader()
            writer.writerows(rows)

        # Wait until every rank has finished writing.
        self.fabric.barrier()

        # Only global rank zero creates the final CSV.
        if self.fabric.is_global_zero:
            with save_path.open("w", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames,
                    delimiter=";",
                )
                writer.writeheader()

                for process_rank in range(world_size):
                    rank_csv_path = save_path.with_name(
                        f"{save_path.stem}.rank{process_rank:04d}.tmp{save_path.suffix}"
                    )

                    with rank_csv_path.open("r", newline="") as rank_file:
                        reader = csv.DictReader(
                            rank_file,
                            delimiter=";",
                        )
                        writer.writerows(reader)

                    rank_csv_path.unlink()

        # Do not let processes continue before the merge is completed.
        self.fabric.barrier()

    def _reduce_epoch_losses(
        self,
        loss_sum: Dict[str, float],
        loss_count: Dict[str, int],
    ) -> Dict[str, float]:

        # All ranks must use the same names and ordering.
        loss_names = sorted(loss_sum.keys())

        if not loss_names:
            return {}

        # Each row contains:
        # [local loss sum, local sample count]
        loss_stats = torch.tensor(
            [[loss_sum[name], loss_count[name]] for name in loss_names],
            dtype=torch.float64,
            device=self.fabric.device,
        )

        # Sum both loss sums and sample counts across all processes.
        loss_stats = self.fabric.all_reduce(
            loss_stats,
            reduce_op="sum",
        )

        epoch_losses = {}

        for i, name in enumerate(loss_names):
            total_loss = loss_stats[i, 0].item()
            total_count = loss_stats[i, 1].item()

            if total_count <= 0:
                raise RuntimeError(f"No samples available to calculate loss '{name}'.")

            epoch_losses[name] = total_loss / total_count

        return epoch_losses

    def _reduce_batch_losses(
        self,
        batch_loss_sum: Dict[str, List[float]],
        batch_loss_count: Dict[str, List[int]],
    ) -> Dict[str, List[float]]:

        loss_names = sorted(batch_loss_sum.keys())

        if not loss_names:
            return {}

        num_batches = len(batch_loss_sum[loss_names[0]])

        # Make sure every local loss history has the same length.
        for name in loss_names:
            if len(batch_loss_sum[name]) != num_batches:
                raise RuntimeError(f"Inconsistent number of batches for loss '{name}'.")
            if len(batch_loss_count[name]) != num_batches:
                raise RuntimeError(
                    f"Inconsistent number of batch counts for loss '{name}'."
                )

        # Shape: [num_batches, number_of_losses, 2]
        # Last dimension: [loss_sum, sample_count].
        batch_stats = torch.zeros(
            (num_batches, len(loss_names), 2),
            dtype=torch.float64,
            device=self.fabric.device,
        )

        for loss_idx, name in enumerate(loss_names):
            batch_stats[:, loss_idx, 0] = torch.tensor(
                batch_loss_sum[name],
                dtype=torch.float64,
                device=self.fabric.device,
            )
            batch_stats[:, loss_idx, 1] = torch.tensor(
                batch_loss_count[name],
                dtype=torch.float64,
                device=self.fabric.device,
            )

        # Aggregate corresponding batch indices across all ranks.
        batch_stats = self.fabric.all_reduce(
            batch_stats,
            reduce_op="sum",
        )

        batch_losses = {}

        for loss_idx, name in enumerate(loss_names):
            total_loss = batch_stats[:, loss_idx, 0]
            total_count = batch_stats[:, loss_idx, 1]

            if torch.any(total_count <= 0):
                raise RuntimeError(
                    f"No samples available for one or more batches of loss '{name}'."
                )

            batch_losses[name] = (total_loss / total_count).cpu().tolist()

        return batch_losses

    def _optimizer_step(self) -> None:
        step_scheduler = self.scheduler is not None and self.scheduler_step_on in (
            "batch",
            "optimizer_step",
        )
        scale = (
            self.grad_scaler.get_scale()
            if step_scheduler and self.grad_scaler is not None
            else None
        )

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        # A lower scale means AMP skipped the optimizer update after an overflow.
        if step_scheduler and (scale is None or self.grad_scaler.get_scale() >= scale):
            self.scheduler.step()

    def _training_batches(self, dataloader, accumulation_counts):
        """Yield host batches and their per-term weights for the current update."""
        if accumulation_counts is None:
            for batch in dataloader:
                yield batch, None
            return

        batches = iter(dataloader)
        while group := list(islice(batches, self.gradient_accumulation_steps)):
            with torch.no_grad():
                # Count from the actual targets on the training device. Only one
                # mask batch is transferred at a time, before any model forward.
                counts_by_batch = [
                    accumulation_counts(self.fabric.to_device(batch["mask"]))
                    for batch in group
                ]
                names = tuple(counts_by_batch[0])
                counts = torch.stack(
                    [
                        torch.stack([item[name] for name in names])
                        for item in counts_by_batch
                    ]
                )
                totals = self.fabric.all_reduce(counts.sum(dim=0), reduce_op="sum")
                # DDP averages gradients across ranks. Cancel that average so
                # each term is divided exactly once by its global count.
                # When a term has no contributors its weight stays zero.
                weights = counts * self.fabric.world_size / totals.clamp_min(1)

            for batch, batch_weights in zip(group, weights):
                yield batch, dict(zip(names, batch_weights))
            del group

    def train_one_epoch(
        self, dataloader: DataLoader
    ) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
        """
        Train model for one epoch.

        Args:
            dataloader (DataLoader): Training data.

        Returns:
            Dict[str, float]: Training statistics and dictionary for loss graph.
        """
        if self.optimizer is None:
            raise RuntimeError("Training requires an optimizer.")
        self.model.train()
        if len(dataloader) == 0:
            raise ValueError("Cannot train on an empty DataLoader.")

        num_batches = 0

        # Epoch-level loss accumulation.
        loss_sum = defaultdict(float)
        loss_count = defaultdict(int)

        # Per-batch loss accumulation, used for the loss graphs.
        batch_loss_sum = defaultdict(list)
        batch_loss_count = defaultdict(list)

        # metrics reset
        if self.seg_metric_manager is not None:
            self.seg_metric_manager.reset()
        if self.cls_metric_manager is not None:
            self.cls_metric_manager.reset()

        accumulation_counts = None
        if self.gradient_accumulation_steps > 1 or self.fabric.world_size > 1:
            accumulation_counts = getattr(self.model, "accumulation_counts", None)
            if accumulation_counts is not None and isinstance(
                self.fabric.strategy, DeepSpeedStrategy
            ):
                # DeepSpeed owns its gradient normalization and update boundaries.
                flog(
                    self.cfg,
                    self.fabric,
                    "warning",
                    "Using batch-mean accumulation with DeepSpeed.",
                )
                accumulation_counts = None

        # tqdm
        progress = create_progress_bar(
            enabled="progress" in self.cfg.verbosity and self.fabric.is_global_zero,
            iterable=self._training_batches(dataloader, accumulation_counts),
            desc="train",
            total=len(dataloader),
        )

        # optimizer
        self.optimizer.zero_grad(set_to_none=True)

        for host_batch, term_weights in progress:

            num_batches += 1
            batch = self.fabric.to_device(host_batch)

            result: Tuple[ModelOutput, LossOutput] = self.model(batch)
            model_output, loss_output = result

            # model output validation
            self._validate_model_output(model_output, batch)

            # loss
            if loss_output.loss is None:
                raise RuntimeError("Model did not return a loss during training")
            loss = loss_output.loss

            # optimizer and gradient accumulation
            if term_weights is None:
                acc_loss = loss / self.gradient_accumulation_steps
            else:
                if term_weights.keys() != loss_output.accumulation_terms.keys():
                    raise ValueError(
                        "Accumulation counts must match the model's loss terms."
                    )
                # Each weighted loss mean is converted to its share of the
                # group-wide mean before the term gradients are combined.
                acc_loss = sum(
                    loss_output.accumulation_terms[name] * weight
                    for name, weight in term_weights.items()
                )
            self.fabric.backward(acc_loss, model=self.model)

            # AMP handles overflow in scaled gradients when the optimizer steps.
            if self.grad_scaler is None:
                bad_grads = []
                for name, p in self.model.named_parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        bad_grads.append(name)
                        flog(
                            self.cfg,
                            self.fabric,
                            "debug",
                            "BAD GRAD:",
                            name,
                            "nan=",
                            torch.isnan(p.grad).any().item(),
                            "inf=",
                            torch.isinf(p.grad).any().item(),
                            "grad_max=",
                            p.grad.detach().abs().nan_to_num().max().item(),
                        )
                if bad_grads:
                    raise RuntimeError("Non-finite gradients")

            if num_batches % self.gradient_accumulation_steps == 0:
                self._optimizer_step()

            # tqdm bar update
            if isinstance(progress, tqdm_type):
                progress.set_postfix(
                    loss=f"{loss.item():.4f}",
                    lr=f"{self.optimizer.param_groups[0]['lr']:.2e}",
                )

            # metrics
            self._metric_update(
                batch,
                seg_output={
                    "logits": model_output.segmentation_logits,
                    "probabilities": model_output.segmentation_probabilities,
                },
                cls_output={
                    "logits": model_output.classification_logits,
                    "probabilities": model_output.classification_probabilities,
                },
            )

            # loss metrics
            batch_size = batch["image"].size(0)
            # Main loss.
            loss_value = loss.detach().item()
            loss_sum["loss"] += loss_value * batch_size
            loss_count["loss"] += batch_size
            batch_loss_sum["loss"].append(loss_value * batch_size)
            batch_loss_count["loss"].append(batch_size)
            for name, value in loss_output.loss_dict.items():
                l_value = value.detach().item()
                loss_sum[name] += l_value * batch_size
                loss_count[name] += batch_size
                batch_loss_sum[name].append(l_value * batch_size)
                batch_loss_count[name].append(batch_size)

        # optimizer and scheduler last step if accumulation does not match number of batches
        remainder = num_batches % self.gradient_accumulation_steps
        if remainder != 0:
            if accumulation_counts is None:
                # The batch-mean path divides by the configured group length.
                # Per-term weights already use the actual partial group counts.
                correction = self.gradient_accumulation_steps / remainder
                for parameter in self.model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)

            self._optimizer_step()

        # scheduler step (per epoch)
        if self.scheduler and self.scheduler_step_on == "epoch":
            self.scheduler.step()

        # metrics compute
        seg_metrics = (
            self.seg_metric_manager.compute() if self.seg_metric_manager else {}
        )
        flog(self.cfg, self.fabric, "info", f"train seg metrics: {seg_metrics}")
        cls_metrics = {}
        if (
            self.cls_metric_manager is not None
            and model_output.classification_probabilities is not None
        ):
            cls_metrics = self.cls_metric_manager.compute()
            flog(self.cfg, self.fabric, "info", f"train cls metrics: {cls_metrics}")

        epoch_losses = self._reduce_epoch_losses(
            loss_sum,
            loss_count,
        )

        batch_losses = self._reduce_batch_losses(
            batch_loss_sum,
            batch_loss_count,
        )

        return {
            "lr": self.optimizer.param_groups[0]["lr"],
            "num_batches": num_batches,
            **epoch_losses,
            **seg_metrics,
            **cls_metrics,
        }, batch_losses

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        save_image_predictions: bool = False,
        save_numpy_predictions: bool = False,
        classification_save_dir: Optional[Path] = None,
        image_save_dir: Optional[Path] = None,
        report_sample_counts: bool = False,
    ) -> Dict[str, float]:
        """
        Evaluate model.

        Args:
            dataloader (DataLoader):
                Evaluation data.

            save_predictions (bool):
                Whether to save segmentation artifacts.

            classification_save_dir (Optional[Path]):
                CSV file path where classification predictions are saved.

            image_save_dir (Optional[Path]):
                Root directory for segmentation artifacts.
                Contains masks, np_masks, and augmentation.

            report_sample_counts (bool):
                Include the number of evaluated images and positive image labels.

        Returns:
            Dict[str, float] : Evaluation statistics.
        """
        self.model.eval()

        save_predictions = save_image_predictions or save_numpy_predictions
        if save_predictions and image_save_dir is None:
            raise ValueError(
                "image_save_dir must be provided when save_predictions=True"
            )

        if len(dataloader) == 0:
            raise ValueError("Cannot evaluate an empty DataLoader.")

        if dataloader.batch_size != 1:
            raise ValueError(
                "Exact distributed evaluation currently requires batch_size=1."
            )

        num_real_samples = getattr(
            dataloader.sampler,
            "num_real_samples",
            None,
        )

        if num_real_samples is None:
            raise RuntimeError(
                "Evaluation dataloader must use ExactDistributedEvalSampler."
            )

        if save_predictions:
            mask_save_dir = image_save_dir / MASK_DEFAULT_PATH
            np_save_dir = image_save_dir / NP_MASK_DEFAULT_PATH
            augmentation_save_dir = image_save_dir / AUGMENTATION_DEFAULT_PATH
            suffix_paths = [augmentation_save_dir / ".yaml"]
            if save_image_predictions:
                suffix_paths.append(mask_save_dir / "_target.png")
            if save_numpy_predictions:
                suffix_paths.append(np_save_dir / ".npy")
            stem_budget = prediction_stem_budget(*suffix_paths)
            for path in suffix_paths:
                path.parent.mkdir(parents=True, exist_ok=True)
            rank_suffix = (
                f"_{self.fabric.global_rank:04d}" if self.fabric.world_size > 1 else ""
            )

        flog(
            self.cfg,
            self.fabric,
            "debug",
            f"Rank {self.fabric.global_rank}: "
            f"real samples={num_real_samples}, "
            f"total forwards={len(dataloader)}, "
            f"dummy forwards={len(dataloader) - num_real_samples}",
        )

        counter = 0

        loss_sum = defaultdict(float)  # handle all extra loss
        loss_count = defaultdict(int)

        classification_rows = []
        positive_images = (
            torch.zeros((), dtype=torch.int64, device=self.fabric.device)
            if report_sample_counts
            else None
        )

        # metrics reset
        if self.seg_metric_manager is not None:
            self.seg_metric_manager.reset()
        if self.cls_metric_manager is not None:
            self.cls_metric_manager.reset()

        # tqdm
        progress = create_progress_bar(
            enabled="progress" in self.cfg.verbosity and self.fabric.is_global_zero,
            iterable=enumerate(dataloader),
            desc="eval",
            total=len(dataloader),
        )

        for batch_idx, batch in progress:

            # Execute the forward pass on every rank.
            # This includes dummy samples.
            result: Tuple[ModelOutput, LossOutput] = self.model(batch)
            model_output, loss_output = result

            # output validation
            self._validate_model_output(model_output, batch)

            # loss
            if loss_output.loss is None:
                raise RuntimeError("Model did not return a loss during evaluation")

            # Discard distributed padding.
            if batch_idx >= num_real_samples:
                if (
                    batch_idx == 0
                    and self.cls_metric_manager is not None
                    and model_output.classification_probabilities is not None
                ):
                    # Preserve the ranking-state dtypes on ranks with no genuine samples.
                    probabilities = model_output.classification_probabilities.reshape(
                        -1
                    )
                    self.cls_metric_manager.update(
                        {"probabilities": probabilities[:0]},
                        batch["label"].reshape(-1).long()[:0],
                        names=("cls_ap", "cls_auroc"),
                    )

                # Ensure that every rank has the same loss dictionary keys
                # before _reduce_epoch_losses() performs its collective.
                loss_sum.setdefault("loss", 0.0)
                loss_count.setdefault("loss", 0)

                for name in loss_output.loss_dict:
                    loss_sum.setdefault(name, 0.0)
                    loss_count.setdefault(name, 0)

                continue

            loss = loss_output.loss
            if positive_images is not None:
                positive_images += (batch["label"] == 1).sum()

            # metrics
            self._metric_update(
                batch,
                seg_output={
                    "logits": model_output.segmentation_logits,
                    "probabilities": model_output.segmentation_probabilities,
                },
                cls_output={
                    "logits": model_output.classification_logits,
                    "probabilities": model_output.classification_probabilities,
                },
            )

            # loss metrics
            batch_size = batch["image"].size(0)
            loss_value = loss.detach().cpu().item()
            loss_sum["loss"] += loss_value * batch_size
            loss_count["loss"] += batch_size
            for name, value in loss_output.loss_dict.items():
                l_value = value.detach().cpu().item()
                loss_sum[name] += l_value * batch_size
                loss_count[name] += batch_size

            # Classification data
            if (
                classification_save_dir is not None
                and model_output.classification_logits is not None
            ):

                logits = model_output.classification_logits.detach().cpu()

                probabilities = model_output.classification_probabilities

                if probabilities is None:
                    raise RuntimeError(
                        "Classification logits are available, but classification "
                        "probabilities are missing."
                    )

                probabilities = probabilities.detach().cpu()

                # Extract a single binary logit.
                if logits.ndim == 2 and logits.shape[1] == 2:
                    # Two-logit classifier:
                    # log(p(class 1) / p(class 0)) = logit_1 - logit_0
                    binary_logits = logits[:, 1] - logits[:, 0]

                elif logits.ndim == 2 and logits.shape[1] == 1:
                    binary_logits = logits.squeeze(1)

                elif logits.ndim == 1:
                    binary_logits = logits

                else:
                    raise ValueError(
                        f"Unexpected classification logits shape: {tuple(logits.shape)}"
                    )

                if probabilities.ndim != 1:
                    raise ValueError(
                        "Classification probabilities must have shape (B,), "
                        f"got {tuple(probabilities.shape)}."
                    )

                if binary_logits.shape != probabilities.shape:
                    raise ValueError(
                        "Classification logits and probabilities have incompatible shapes: "
                        f"{tuple(binary_logits.shape)} vs {tuple(probabilities.shape)}"
                    )

                predicted_labels = (probabilities >= self.cls_threshold).long()

                target_labels = batch["label"].detach().cpu().long().reshape(-1)

                generators = batch["generator"]

                for i in range(len(target_labels)):
                    classification_rows.append(
                        {
                            "rank": self.fabric.global_rank,
                            "image_id": batch["image_id"][i],
                            "counter": counter + i,
                            "generator": generators[i],
                            "label": int(target_labels[i]),
                            "logit": float(binary_logits[i]),
                            "probability": float(probabilities[i]),
                            "prediction": int(predicted_labels[i]),
                        }
                    )

            # Save segmentation artifacts
            seg_probs = model_output.segmentation_probabilities

            if save_predictions and seg_probs is not None:
                for i in range(seg_probs.shape[0]):
                    original_filename, filename = prediction_file_stems(
                        batch["image_id"][i],
                        f"_{counter + i}{rank_suffix}",
                        stem_budget,
                    )
                    augmentation_path = augmentation_save_dir / f"{filename}.yaml"
                    if original_filename != filename:
                        original_path = (
                            augmentation_save_dir / f"{original_filename}.yaml"
                        )
                        flog(
                            self.cfg,
                            self.fabric,
                            "warning",
                            "Shortened prediction export path\n"
                            f"  Original  {original_path.absolute()}\n"
                            f"  Shortened {augmentation_path.absolute()}",
                        )

                    prob_map = seg_probs[i]

                    # Save raw continuous prediction
                    if save_numpy_predictions:
                        np.save(
                            np_save_dir / f"{filename}.npy",
                            prob_map.detach().cpu().numpy(),
                        )

                    # Save augmentation metadata
                    save_augmentation_yaml(
                        augmentation_path,
                        image_id=batch["image_id"][i],
                        generator=batch["generator"][i],
                        augmentation=batch["augmentation"][i],
                    )

                    # Save original image
                    if save_image_predictions:
                        save_image(
                            batch["image"][i].float(),
                            mask_save_dir / f"{filename}_image.png",
                        )

                        # Save probability visualization
                        save_image(
                            prob_map.clamp(0, 1),
                            mask_save_dir / f"{filename}_prob.png",
                        )

                        # Save binary prediction
                        save_image(
                            (prob_map > self.seg_threshold).float(),
                            mask_save_dir / f"{filename}_pred.png",
                        )

                        # Save ground-truth mask
                        save_image(
                            batch["mask"][i].float(),
                            mask_save_dir / f"{filename}_target.png",
                        )

            counter += batch_size

        # metrics compute
        seg_metrics = (
            self.seg_metric_manager.compute() if self.seg_metric_manager else {}
        )
        cls_metrics = {}
        if (
            self.cls_metric_manager is not None
            and model_output.classification_probabilities is not None
        ):
            cls_metrics = self.cls_metric_manager.compute()

        self._save_classification_csv(
            classification_rows,
            classification_save_dir,
        )

        epoch_losses = self._reduce_epoch_losses(
            loss_sum,
            loss_count,
        )

        sample_counts = {}
        if positive_images is not None:
            samples = dataloader.sampler.total_size
            positives = int(
                self.fabric.all_reduce(positive_images, reduce_op="sum").item()
            )
            sample_counts = {"samples": samples, "positive_images": positives}
            if "cls_auroc" in cls_metrics and positives in (0, samples):
                cls_metrics["cls_auroc"] = float("nan")

        return {
            **epoch_losses,
            **seg_metrics,
            **cls_metrics,
            **sample_counts,
        }

    def save_checkpoint(
        self,
        checkpoint_path: Path = None,
        extra_info: Optional[dict] = {},
    ) -> None:
        """
        Save training checkpoint.
        """

        checkpoint = {
            "model": self.model,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
        }
        if self.grad_scaler is not None:
            checkpoint["precision"] = self.fabric.strategy.precision

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        self.fabric.save(str(checkpoint_path), extra_info | checkpoint)

        flog(self.cfg, self.fabric, "info", f"Saving checkpoint")

    def load_checkpoint(
        self,
        checkpoint_path: Path,
        restore_optimizer: bool = False,
        restore_scheduler: bool = False,
        *,
        restore_model: bool = True,
        restore_precision: bool = False,
    ) -> Dict:
        """
        Restore the requested state from a checkpoint.
        Optimizer and scheduler states are restored only when their corresponding flags are enabled.
        Any remaining checkpoint entries are returned as metadata.

        Args:
            checkpoint_path: Path to the checkpoint file to load.
            restore_optimizer: If True, restores the optimizer state from the checkpoint. Defaults to False.
            restore_scheduler: If True, restores the learning-rate scheduler state from the checkpoint. Defaults to False.
            restore_model: Restore weights. Disable at a window boundary that resets the model.
            restore_precision: Resume the AMP scaler independently of optimizer reuse.

        Returns:
            Dict: Checkpoint entries not consumed when restoring the requested model, optimizer, and scheduler states.

        Raises:
            FileNotFoundError: If the checkpoint file does not exist.
            RuntimeError: If the checkpoint cannot be loaded or its state is incompatible with the configured objects.
        """

        saved_checkpoint = {}
        # DeepSpeed can only read native checkpoints with an initialized engine.
        if not isinstance(self.fabric.strategy, DeepSpeedStrategy):
            saved_checkpoint = self.fabric.load(str(checkpoint_path))
            if restore_model:
                self._warn_checkpoint_model_mismatch(saved_checkpoint.get("model"))

        checkpoint = {"model": self.model} if restore_model else {}
        if restore_optimizer:
            checkpoint["optimizer"] = self.optimizer
        if (
            (restore_optimizer or restore_precision)
            and self.grad_scaler is not None
            and "precision" in saved_checkpoint
        ):
            checkpoint["precision"] = self.fabric.strategy.precision
        if restore_scheduler:
            checkpoint["scheduler"] = self.scheduler

        if not checkpoint:
            return saved_checkpoint
        remainder = self.fabric.load(str(checkpoint_path), checkpoint)

        return remainder

    def _warn_checkpoint_model_mismatch(self, saved_state: Any) -> None:
        """Warn about model state-dict incompatibilities before loading."""

        if not isinstance(saved_state, dict):
            flog(
                self.cfg,
                self.fabric,
                "warning",
                "Cannot inspect model compatibility: checkpoint has no "
                "recognizable 'model' state dictionary.",
            )
            return

        current_state = self.model.state_dict()

        current_keys = set(current_state)
        saved_keys = set(saved_state)

        missing_keys = sorted(current_keys - saved_keys)
        unexpected_keys = sorted(saved_keys - current_keys)

        shape_mismatches = []
        for key in sorted(current_keys & saved_keys):
            saved_tensor = saved_state[key]
            current_tensor = current_state[key]

            if (
                hasattr(saved_tensor, "shape")
                and hasattr(current_tensor, "shape")
                and saved_tensor.shape != current_tensor.shape
            ):
                shape_mismatches.append(
                    f"{key}: checkpoint={tuple(saved_tensor.shape)}, "
                    f"model={tuple(current_tensor.shape)}"
                )

        issues = []

        if missing_keys:
            issues.append(
                f"Missing checkpoint parameters ({len(missing_keys)}): "
                f"{missing_keys[:10]}"
            )

        if unexpected_keys:
            issues.append(
                f"Unexpected checkpoint parameters ({len(unexpected_keys)}): "
                f"{unexpected_keys[:10]}"
            )

        if shape_mismatches:
            issues.append(
                "Tensor shape mismatches:\n  " + "\n  ".join(shape_mismatches[:10])
            )

        if issues:
            flog(
                self.cfg,
                self.fabric,
                "warning",
                "Checkpoint/model incompatibility detected:\n" + "\n".join(issues),
            )
