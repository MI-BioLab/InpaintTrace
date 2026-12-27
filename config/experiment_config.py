from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import ceil
from typing import Any, List, Literal, Optional, Set

from config.component_config import ComponentConfig
from util.constants import RESULT_FOLDER, TEST_SEED
from window.strategy.all_generators import AllGenerators


@dataclass
class RuntimeConfig:
    """
    Runtime execution configuration.

    Controls hardware execution, distributed strategy, and numerical precision.

    Attributes:
        accelerator (Literal["cpu", "cuda", "mps"]):
            Device backend used for training and evaluation. Defaults to "cuda".

        devices (int):
            Number of devices used by Fabric. Defaults to 1.

        strategy:
            Fabric strategy. Use "ddp_find_unused_parameters_true" when some
            trainable parameters do not contribute to the loss. Defaults to "auto".

        precision (Literal["32-true", "16-mixed", "bf16-mixed"]):
            Numerical precision used during training and evaluation. Defaults to "16-mixed".

        float32_matmul_precision (Literal["highest", "high", "medium"]):
            Defaults to "high". See torch.set_float32_matmul_precision().

    """

    accelerator: Literal["cpu", "cuda", "mps"] = "cuda"
    devices: int = 1
    strategy: Literal[
        "auto", "ddp", "ddp_find_unused_parameters_true", "ddp_spawn", "deepspeed"
    ] = "auto"
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "16-mixed"
    float32_matmul_precision: Literal["highest", "high", "medium"] = "high"


@dataclass
class ExecutionConfig:
    """
    Experiment execution and checkpoint-resumption configuration.

    Attributes:
        skip_train (bool): If True, loads only the test dataset and performs
            evaluation only. Defaults to False.
        reuse_model_weights (bool): If True, carries model weights across windows.
            Otherwise, initializes a fresh model for each window. Defaults to False.
        restart_from_last_window (bool): If True, resumes from the window following
            the last completed window for this experiment. Defaults to False.
        restart_from_last_completed_checkpoint (bool): If True, restores the state
            from the last completed checkpoint. Overrides restart_from_last_window setting.
            Defaults to False.
        load_checkpoint_in_window (List[Optional[str]]): List specifying the checkpoint to load at the beginning of each training window.
            The element at index i corresponds to window i, starting from the first window at index 0.
            If the element is a string, it specifies the checkpoint to load for that window.
            If the element is None, no checkpoint is loaded for that window.
            If the list does not contain an element for a given window, no checkpoint is loaded for that window.
            An empty list disables explicit per-window checkpoint loading.
            Defaults to an empty list.
    """

    skip_train: bool = False
    reuse_model_weights: bool = False
    restart_from_last_window: bool = False
    restart_from_last_completed_checkpoint: bool = False
    load_checkpoint_in_window: List[Optional[str]] = field(default_factory=list)


@dataclass
class OutputConfig:
    """
    Experiment output and artifact-saving configuration.

    Attributes:
        result_folder (str): Defines the folder where all experiment results are saved. Defaults to the value of RESULT_FOLDER.
        save_masks_as_img (bool): If True, saves images, probabilities (in unit8), predictions and segmentation masks. Defaults to False.
        save_masks_as_np (bool): If True, saves probabilities as .npy file. Default to False.
        save_masks_mode (Optional[Literal["window", "end"]]):
            Determines when masks are saved: "window" after each
            window, "end" after all windows, or None to disable mask image saving.
            Defaults to None.
        save_classification_predictions (bool): Save per-image classification predictions
            as CSV at export steps. Defaults to True.
    """

    result_folder: str = RESULT_FOLDER
    save_masks_as_img: bool = False
    save_masks_as_np: bool = False
    save_masks_mode: Optional[Literal["window", "end"]] = None
    save_classification_predictions: bool = True


@dataclass
class TrainDataLoaderConfig:
    """
    Training DataLoader configuration.
    Controls batching, sample ordering, multiprocessing, and class balancing.

    Attributes:

        batch_size (int):
            Number of samples per batch.

        sample_multiplier (int): Multiplier used by the training data pipeline to
            repeat or expand samples.

        train_transform (ComponentConfig): Builder configuration for training augmentations.

        collate_policy (ComponentConfig): Builder configuration for the training batch collation
            policy.

        shuffle (bool):
            Whether to shuffle training samples. Defaults to False.

        num_workers (int):
            Number of subprocesses used for data loading.
            A value of 0 loads data in the main process.
            Defaults to 0.

        pin_memory (bool):
            Whether to use pinned host memory to accelerate host-to-device
            transfers. Defaults to False.

        drop_last (bool): Whether to discard an incomplete final batch. Defaults to False.


        class_balancing (bool):
            Adjust real-image repeats to match the total number of generated
            samples when both classes are present. Defaults to True.
    """

    batch_size: int
    sample_multiplier: int
    train_transform: ComponentConfig
    collate_policy: ComponentConfig
    shuffle: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    drop_last: bool = False
    class_balancing: bool = True


@dataclass
class TestDataLoaderConfig:
    """
    Evaluation DataLoader configuration.

    Controls data loading and optional class balancing during evaluation.

    Evaluation uses batch size one, a fixed sample order, and the default
    preprocessing defined by InpaintingDataset.

    Attributes:

        num_workers (int):
            Number of subprocesses used for data loading. Defaults to 0.

        pin_memory (bool):
            Whether to use pinned host memory for device transfers.
            Defaults to False.

        class_balancing (bool):
            Adjust real-image repeats to match the total number of generated
            samples when both classes are present. Defaults to True.
    """

    num_workers: int = 0
    pin_memory: bool = False
    class_balancing: bool = True


@dataclass
class DatasetConfig:
    """Source, window strategy, and sample selection for one dataset.

    Set `ExperimentConfig.train_dataset` to a training source and put
    test sources in `ExperimentConfig.test_datasets`. The placement
    determines which split the runner opens. `EvaluationDatasetConfig` is
    a compatibility name for this class.

    Attributes:
        name: A descriptive name for training. For evaluation it also identifies
            the output directory and must be unique within the experiment,
            ignoring case. Use ASCII letters, digits, underscores, and hyphens,
            starting with a letter or digit. Windows device names are reserved.
        dataset_path: A Hugging Face DatasetDict saved with `save_to_disk()`,
            containing the required `train` or `test` split. Evaluation can
            also point directly to a saved test Dataset.
        timeline: Ordered generator labels passed to the strategy. Real images
            have an empty generator label and the built-in strategies include
            them automatically. With AllGenerators, an empty timeline selects
            only real images.
        window_strategy: Builder for the dataset's window strategy. The default,
            AllGenerators, creates one window containing the entire timeline.
            Training windows determine the run schedule. Each evaluation window
            runs at the matching run window index. CustomWindows takes an
            explicit ordered list of Window definitions.
        selector: Optional predicate that takes one sample's original metadata
            and returns True to keep it. Image and mask columns are excluded.
            Selection runs once before window filtering, replay, and balancing.
            None keeps every sample. Use a deterministic module-level function
            for multiprocessing strategies that pickle the configuration.
    """

    name: str
    dataset_path: str
    timeline: List[str]
    window_strategy: ComponentConfig = field(
        default_factory=lambda: ComponentConfig(builder=AllGenerators)
    )
    selector: Optional[Callable[[Mapping[str, Any]], bool]] = None


EvaluationDatasetConfig = DatasetConfig


SchedulerStep = Literal["batch", "optimizer_step", "epoch"]


@dataclass(frozen=True)
class SchedulerContext:
    """Training plan for one window, based on the prepared dataloader."""

    window_index: int
    epochs_per_window: int
    batches_per_epoch: int
    batch_size_per_rank: int
    world_size: int
    gradient_accumulation_steps: int

    @property
    def optimizer_updates_per_epoch(self) -> int:
        """Planned updates per rank, including a partial accumulation group."""
        return ceil(self.batches_per_epoch / self.gradient_accumulation_steps)

    @property
    def optimizer_updates_per_window(self) -> int:
        """Planned updates for the full window, including on resume."""
        return self.optimizer_updates_per_epoch * self.epochs_per_window

    @property
    def nominal_effective_batch_size(self) -> int:
        """Number of samples in a full accumulation group across all ranks."""
        return (
            self.batch_size_per_rank
            * self.world_size
            * self.gradient_accumulation_steps
        )


@dataclass
class SchedulerConfig:
    """
    Learning-rate scheduler configuration.

    Attributes:
        scheduler (ComponentConfig):
            Builder configuration for the learning-rate scheduler.

        step_on (SchedulerStep):
            Step after each successful optimizer update ("optimizer_step" or
            "batch") or once per epoch ("epoch").
        resolve_kwargs:
            Optional function that derives scheduler arguments from the window
            context. Explicit component kwargs override its results. If omitted,
            the existing OneCycleLR and CosineAnnealingLR defaults apply.
    """

    scheduler: ComponentConfig
    step_on: SchedulerStep
    resolve_kwargs: Callable[[SchedulerContext], Mapping[str, Any]] | None = None


@dataclass
class ModelConfig:
    """
    Model and optimization configuration.

    Attributes:
        model (ComponentConfig): Builder configuration for the model architecture.
        optimizer (ComponentConfig): Builder configuration for the optimizer.
        scheduler (Optional[SchedulerConfig]): Optional learning-rate scheduler configuration.
            Defaults to None.
    """

    model: ComponentConfig
    optimizer: ComponentConfig
    scheduler: Optional[SchedulerConfig] = None


@dataclass
class TrainingConfig:
    """
    Training loop configuration.

    Attributes:

        epochs_per_window (int):
            Number of optimization epochs performed for each temporal window.

        segmentation_threshold (float):
            Probability threshold used to convert segmentation logits into
            binary predictions for metrics and mask generation.
            Defaults to 0.5.

        classification_threshold (float):
            Probability threshold used by binary classification metrics.
            Defaults to 0.5.

        gradient_accumulation_steps (int):
            Number of batches whose gradients are accumulated before an
            optimizer update.
            Allows increasing the effective batch size without increasing GPU
            memory usage. The effective batch size is approximately
            batch_size * gradient_accumulation_steps * number_of_devices.
            Defaults to 1.
        seed (int):
            Base seed for model initialization, training sampling, replay, and
            augmentation. Use an integer in the unsigned 32-bit range.
            Defaults to the benchmark test seed for reproducibility.
    """

    epochs_per_window: int
    segmentation_threshold: float = 0.5
    classification_threshold: float = 0.5
    gradient_accumulation_steps: int = 1
    seed: int = TEST_SEED


@dataclass(kw_only=True)
class ExperimentConfig:
    """
    Top-level experiment configuration.

    Contains dataset sources and their window schedules, together with settings
    for runtime, execution, outputs, data loading, model optimization, and training.

    Attributes:
        experiment_name (str):
            Name identifying the experiment. Allows to continue a previously interrupted experiment by using the same name.

        runtime (RuntimeConfig): Hardware, distributed execution, and numerical precision settings.

        train_dataset: Source of the training split and run window schedule.
            Evaluation-only runs can omit it when driven by a checkpoint list.
            Automatic resume uses this schedule to preserve training indices.

        test_datasets: One or more named test sources. Add an explicit
            entry to evaluate the test split of the training source.

        execution (ExecutionConfig): Training control and checkpoint-resumption settings.

        output (OutputConfig): Settings controlling saved artifacts.

        train_dataloader (TrainDataLoaderConfig):
            Configuration of the training DataLoader.

        test_dataloader (TestDataLoaderConfig):
            Settings shared by every evaluation loader.

        model (ModelConfig): Model, optimizer, and scheduler settings.

        training (TrainingConfig):
            Training-loop parameters and prediction thresholds.

        verbosity (Set[Literal["info", "warning", "progress", "debug"]]): Information levels enabled during execution. Default logs everything.
    """

    experiment_name: str
    runtime: RuntimeConfig
    train_dataset: Optional[DatasetConfig] = None
    test_datasets: List[DatasetConfig]
    execution: ExecutionConfig
    output: OutputConfig
    train_dataloader: TrainDataLoaderConfig
    test_dataloader: TestDataLoaderConfig
    model: ModelConfig
    training: TrainingConfig
    verbosity: Set[Literal["info", "warning", "progress", "debug"]] = field(
        default_factory=lambda: {"info", "warning", "progress", "debug"}
    )
