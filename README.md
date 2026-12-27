# InpaintTrace

InpaintTrace evaluates detectors on images that already contain inpainted regions. It measures pixel-level localization and can also evaluate whether an image was manipulated when the model provides a binary classification head.

## TODO

- Release benchmark dataset

## Run the CPU example

Start in the repository root with a Python 3.11 environment. If you already have a working InpaintTrace environment, you can skip installation. Use the commands below to select the CPU PyTorch wheels for Windows or Linux and install the benchmark dependencies from [requirements.txt](requirements.txt).

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m experiment.example
```

For another platform or a GPU environment, use the matching Torch and torchvision wheels from the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v2110). Individual detectors can require additional packages, source checkouts, and weights.

The [example](experiment/example.py) creates a tiny synthetic dataset in `results/example_dataset/`, trains a two-layer segmentation model for one epoch, and evaluates it once. It uses no pretrained weights. Its outputs include `results/example_cpu/logs/train.csv`, `results/example_cpu/eval/demo/logs/eval.csv`, and a checkpoint in `results/example_cpu/checkpoints/000/`. The scores are useful for checking the pipeline on a new installation.

## Train or evaluate a model

Each model has one training preset and one evaluation-only preset. Run either command from the repository root and pass the model ID.

```sh
python -m experiment.train sparsevit
python -m experiment.eval sparsevit
```

| Model | ID |
| --- | --- |
| Mesorch and Mesorch-P | `mesorch`, `mesorch_p` |
| MVSSNet with CASIA or DEFACTO weights | `mvssnet_casia`, `mvssnet_defacto` |
| SparseViT | `sparsevit` |
| ConvNeXt V2 Huge | `convnextv2_huge` |
| DINOv3 segmentation, classification, or AIGenBench | `dinov3_seg`, `dinov3_cls`, `dinov3_aigenbench` |
| U-Net segmentation or segmentation with classification | `unet`, `unet_cls` |

Both commands default to `dataset/hf_dataset` and write under `results/`. Use `--dataset` and `--results` to override those paths. The [model presets](experiment/_presets.py) list the expected weight paths under `model_checkpoint/`. Supply `--weights` to use a different native weight file. For the DINOv3 presets, clone the [official DINOv3 source](https://github.com/facebookresearch/dinov3) into `dinov3_repo/`.

```sh
git clone https://github.com/facebookresearch/dinov3.git dinov3_repo
```

The evaluation preset opens only the test split and evaluates all generators in the benchmark timeline. Add `--checkpoint path/to/checkpoint.ckpt` to evaluate weights saved by InpaintTrace. ConvNeXt V2 Huge, the DINOv3 linear heads, and both U-Nets require that checkpoint for evaluation because their task heads are trained in this project. The training preset starts a fresh run by default. Use `--checkpoint` to initialize it from a trained checkpoint or `--resume` to continue from its rolling checkpoint. Training defaults to one GPU. Use `--devices` and `--batch-size` to set the GPU count and batch size per GPU.

### Evaluate external datasets

```sh
python -m experiment.eval_external sparsevit
```

Place the saved splits in `dataset/hf_dataset_tgif`, `dataset/hf_dataset_tgif2`, `dataset/hf_dataset_brgen`, and `dataset/hf_dataset_sagid`, or pass their common parent with `--dataset-root`. Each source gets its own evaluation report using the generator labels in its test split and its original class distribution. The command accepts the same model IDs, native weights, and trained checkpoints as the benchmark evaluation.

For custom experiments, use the [CPU example](experiment/example.py) as a template. A custom launcher can pass its config to `main(cfg)`.

## Read and create an experiment config

[ExperimentConfig](config/experiment_config.py) describes an entire run. A [ComponentConfig](config/component_config.py) holds a callable in `builder` and its constructor arguments in `kwargs`. For example, `ComponentConfig(ExampleDetector)` tells the runner to build the model with `ExampleDetector()`.

| Field | What to set |
| --- | --- |
| `experiment_name` | A run identifier and output directory name. Use a new name for each run you want to keep separately. Keep the existing name when resuming. |
| `runtime` | Device type, device count, Fabric strategy, and precision. Start with one device and `strategy="auto"`. The CPU example uses `precision="32-true"`. |
| `train_dataset` | The source of the train split and the window strategy that drives training. |
| `test_datasets` | One or more named evaluation sources. To evaluate the test split of the training dataset, add it here explicitly. |
| `execution` | Whether to train, whether to carry model weights across windows, and how to load or resume checkpoints. |
| `output` | The results directory and the mask export format and schedule. |
| `train_dataloader` | Batch size **per rank**, sample repetition and balancing, shuffle, workers, training transforms, and collation. |
| `test_dataloader` | Worker count, pinned memory, and class balancing shared by all evaluation sources. Evaluation uses batch size one and a fixed sample order. |
| `model` | Model builder and arguments, optimizer, and optional scheduler. |
| `training` | Epochs per window, gradient accumulation, prediction thresholds, and training seed. |
| `verbosity` | Enabled log categories. Include `"warning"` to see schedule mismatches or missing generators. |

A regular training run requires a training source and at least one evaluation source. The runner evaluates after every epoch. For a CUDA DDP run, use a launch configuration consistent with the number of ranks and GPUs you allocate. Use `ddp_find_unused_parameters_true` when the model has trainable parameters that can be absent from the loss graph. A full accumulation group has nominal batch size `batch_size × world_size × gradient_accumulation_steps`.

`StackCollate` requires equal spatial dimensions within each training batch. The example uses fixed-size inputs and `IdentityPipeline`. If training transforms can change sizes, add a final joint resize before stacking, or choose a collator appropriate for variable sizes. Evaluation uses the benchmark's [fixed preprocessing policy](data/inpainting_dataset.py), including its own augmentation stream.

### Dataset format and selection

Save a Hugging Face `DatasetDict` with `save_to_disk()`. Point `dataset_path` to the directory that contains `dataset_dict.json` and the split folders. Training opens its configured `train` split. Each evaluation source opens its `test` split, or can point directly at a standalone saved test `Dataset`. The benchmark ignores a `validation` split if one is present. The example's [dataset builder](experiment/example.py) shows how to store typed image and mask columns.

| Field | Expected contents |
| --- | --- |
| `image` | An image decoded as RGB and converted to a tensor in `[0, 1]`. |
| `mask` | A spatially aligned image decoded as grayscale. Positive mask values become foreground. Use zero everywhere for a real image. |
| `label` | Binary image label. Use `0` for real and `1` for manipulated. |
| `generator` | Exact generator label used in the timeline. Use the empty string `""` for real images. |
| `origin_dataset`, `image_id` | Source name and sample identifier for results and exports. |

The benchmark's reference datasets also include these optional metadata fields.

| Field | Stored type | Meaning |
| --- | --- | --- |
| `mask_id` | String | Identifier for the source mask, which may be empty. |
| `inpaint_type` | String | Manipulation category. Values vary by dataset and may be empty for real images. |
| `conditioning` | String | Dataset-specific information about how the image generation was conditioned. It may be empty. |
| `paired_real_images` | List of strings | Identifiers or references for associated real images. An empty list means no pairing was recorded. |

These fields are optional for the runner. To use them, provide a `DatasetConfig.selector` that receives the stored metadata and returns whether to keep the sample. Selection happens before window filtering, replay, and balancing, without decoding images or masks. Without a selector, all rows are eligible for window filtering. Define the predicate at module scope if the launcher needs to serialize the configuration.

For example, this selector keeps manipulated rows whose `inpaint_type` is exactly `"inpaint"`. Inspect the values in your dataset before using it.

```python
def keep_inpainted(sample):
    return sample["label"] == 1 and sample.get("inpaint_type") == "inpaint"
```

Two evaluation entries with the same path can have different names, selectors, and strategies. They share the opened split within a process and have separate loaders, augmentation state, metrics, and outputs.

Training's `sample_multiplier` repeats samples to expose them to multiple augmentations. When `class_balancing` is enabled and both classes are present, the sampler adjusts real-image repetitions to match the total number of manipulated samples. The evaluation counts in the CSV reflect the sampled sequence after balancing.

### Window strategies

Each source has its own timeline. For a timeline of `a, b, c`, the built-in strategies include the generators shown below, plus real images.

| Strategy | Window 0 | Window 1 | Window 2 |
| --- | --- | --- | --- |
| `AllGenerators` | a, b, c | | |
| `CurrentPeriod` | a | b | c |
| `PastPeriod` | a | a, b | a, b, c |
| `NextPeriod` | b | c | c |
| `WholePeriod` | a, b | a, b, c | a, b, c |

The training strategy determines how many windows run. Each evaluation strategy supplies a window at the same index. The runner warns when the counts differ, skips a source at indices it lacks, and ignores extra evaluation windows. `AllGenerators` with an empty timeline selects real images only. For precise control, pass explicit `Window` definitions to `CustomWindows`. Include `""` in the window if you want real images. Training windows can also sample earlier generators using `ReplaySource` entries.

### How evaluation runs

- **When it runs.** A training run evaluates each active test dataset after every epoch with the weights from that epoch. An evaluation-only run skips the training split and evaluates once per scheduled step, using the model weights selected for that step.
- **Which samples it sees.** Each pass uses the named dataset's selector and the generators in its evaluation window, with a batch size of one and a fixed sample order. Evaluation uses no training replay. If evaluation class balancing is enabled, repeated samples contribute to the reported counts and metrics.
- **How it transforms inputs.** Evaluation uses the [benchmark preprocessing](data/inpainting_dataset.py), including joint image/mask resizing and image-only perturbations such as JPEG compression, grayscale conversion, and noise. Training uses the pipeline from `train_dataloader.train_transform`. Every evaluation pass resets its random stream using the fixed test seed plus global rank. This gives each pass the same starting stream for a given rank, regardless of the training seed and the dataset's position in the evaluation list. The transform drawn for a particular image can change if its position in the sequence or its rank or worker assignment changes.
- **What it computes.** Training enables gradients and updates model parameters. Evaluation uses `model.eval()` and disables gradients. It runs the model and loss on each sample, resets metric state for every dataset, and reports segmentation metrics and, for models that supply classification outputs, image-level metrics. In a distributed run, all ranks execute the same number of forward passes. Only actual samples contribute to losses, metrics, sample counts, and exports.
- **What it saves.** Each pass logs metrics under its dataset name. Per-image classification predictions and optional mask, probability, and augmentation exports are eligible on the final epoch of each training window and on every evaluation-only step. See [Read results and use TensorBoard](#read-results-and-use-tensorboard) for export settings and paths.

### Fresh runs, checkpoints, and resume

| Intent | Configuration and behavior |
| --- | --- |
| Start training from scratch or from pretrained weights | Leave both restart flags off. Pass any native pretrained weight path to the model builder. |
| Load a specific benchmark checkpoint | Put its path at the corresponding zero-based index in `execution.load_checkpoint_in_window`. A `None` entry means no manual load in that window. Manual loads normally initialize model weights for the window. |
| Continue at the next window | Enable `restart_from_last_window`. The runner finds the most recent completed `checkpoints/<window>/checkpoint.ckpt` and starts at the following index. |
| Continue from the most recent completed epoch | Enable `restart_from_last_completed_checkpoint`. The runner reads `last/checkpoint.ckpt`, restores the training state for a mid-window resume, and continues at the next epoch. If that epoch completed its window, the run moves to the next window. |

`restart_from_last_completed_checkpoint` takes precedence over `restart_from_last_window` and requires the rolling checkpoint to exist. Both the run name and the results root must match the original run on resume. The runner keeps a separate optimizer and scheduler per window. `reuse_model_weights=True` carries weights into the next window, while `False` rebuilds the model at each window boundary. When resuming inside a window, its saved state takes precedence over that window's manual initialization.

For evaluation only, use `ExecutionConfig(skip_train=True, load_checkpoint_in_window=[...])` and set `train_dataset=None` when automatic resume is off. This runs at least one evaluation step, or one per checkpoint-list entry when the list is longer. Set the test strategy to supply an evaluation window for each step. An automatic resume still needs a training dataset config for its window schedule, but evaluation-only mode does not open its training split.

For repeatability, keep the dataset and config, worker and rank counts, software, and hardware fixed. `TrainingConfig.seed` controls training randomness and defaults to the fixed test seed of 42. The runner reseeds evaluation before each dataset pass independently of the training seed. The augmentation stream depends on sample order and rank and worker assignment, so the same image can receive different transforms in different windows. When resuming, use the training seed saved in the run's `config.yaml`.

## Add a model and loss

Subclass [BenchmarkModel](model/benchmark_model.py) and use your class as the model `ComponentConfig.builder`. The runner calls the stages in order.

| Method | Contract |
| --- | --- |
| `preprocess(images)` | Takes RGB images in `[0, 1]` with shape `(B, 3, H, W)`. Apply any normalization required by the model's weights here. Return model inputs and any context, such as the original size. The base method passes images through. |
| `backbone(inputs)` | Return the model's raw predictions. Keep the operations differentiable for training. |
| `postprocess(predictions, context)` | Return `ModelOutput` with segmentation logits and probabilities matching the target mask shape `(B, 1, H, W)`. If your model resizes internally, resize the logits back before returning them. For logits already at mask size, the base implementation supplies sigmoid probabilities. |
| `compute_loss(output, segmentation_target, classification_target)` | Return a `LossOutput` with a scalar `loss`. Training backpropagates through it. Evaluation also requires this loss so it can report it. |

SparseViT, Mesorch, and Mesorch-P apply ImageNet normalization after resizing in training and evaluation. Use the original code revision to reproduce runs that used unnormalized inputs, including evaluations of checkpoints fine-tuned with that preprocessing.

The example model implements `backbone()` and `compute_loss()` and uses the inherited preprocessing and postprocessing. It uses binary cross-entropy with logits, which takes raw logits and floating-point binary masks. If a custom objective combines multiple terms, you can report them in `LossOutput.loss_dict` for logging. `ModelOutput.extras` can carry model-specific tensors to the loss. For DDP, keep diagnostic-only tensors detached if they come from branches the loss does not use.

For optional binary classification, populate both `classification_logits` and `classification_probabilities`. The probabilities should be the manipulated-class probability per image, preferably shaped `(B,)`. Use sigmoid for a single logit or the positive-class softmax probability for two logits. Segmentation outputs are still required by the trainer.

### Accumulate composed losses

A standard scalar loss uses batch-mean accumulation. If different loss terms average over different subsets, a model can opt into per-term normalization. Return differentiable, weighted batch means in `LossOutput.accumulation_terms` and implement `accumulation_counts(mask)` to return their scalar denominators in matching order. For example, one term can average across all pixels while another averages only across images with an edited region. The trainer combines the counts across the full optimizer update, including DDP ranks and a partial final group. A term with no eligible entries in the group contributes zero. DeepSpeed uses the scalar accumulation path.

## Configure a scheduler

Set `cfg.model.scheduler = None` for a constant learning rate. For a standard schedule, place the scheduler builder and arguments in `SchedulerConfig`.

```python
import torch

from config.component_config import ComponentConfig
from config.experiment_config import SchedulerConfig

cfg.model.scheduler = SchedulerConfig(
    scheduler=ComponentConfig(
        torch.optim.lr_scheduler.CosineAnnealingLR,
        {"eta_min": 1e-6},
    ),
    step_on="optimizer_step",
)
```

`"optimizer_step"` and its alias `"batch"` step after a successful optimizer update, so gradient accumulation does not advance the schedule on each microbatch. `"epoch"` steps once per epoch. Without a resolver, cosine annealing fills in an omitted `T_max` using the planned optimizer updates or epochs in the window. `OneCycleLR` gets `epochs` and `steps_per_epoch` from the window and should use `"optimizer_step"`. Set its `max_lr` explicitly. Other builders receive the configured keyword arguments as-is.

For a custom scheduler, supply a module-level builder that takes the optimizer first and returns a scheduler with a no-argument `step()` method. A module-level `resolve_kwargs(context)` can calculate arguments from the training loader after Fabric has prepared it.

```python
from torch.optim.lr_scheduler import LambdaLR

from config.component_config import ComponentConfig
from config.experiment_config import SchedulerConfig, SchedulerContext


def build_linear_decay(optimizer, *, total_updates: int, floor_ratio: float):
    def ratio(update: int) -> float:
        progress = min(update / total_updates, 1.0)
        return 1.0 - (1.0 - floor_ratio) * progress

    return LambdaLR(optimizer, ratio)


def resolve_decay(context: SchedulerContext):
    return {"total_updates": context.optimizer_updates_per_window}


cfg.model.scheduler = SchedulerConfig(
    scheduler=ComponentConfig(build_linear_decay, {"floor_ratio": 0.1}),
    step_on="optimizer_step",
    resolve_kwargs=resolve_decay,
)
```

`SchedulerContext` provides the window index, epochs per window, batches per epoch, batch size per rank, world size, and accumulation steps. It also exposes the nominal effective batch size and planned updates per epoch and window. The planned count includes the final partial accumulation group. AMP can skip an update when it detects overflow.

When a resolver is supplied, its arguments replace the built-in inference rules. Explicit `ComponentConfig.kwargs` take precedence over values returned by the resolver. A scheduler is built for the full window before its state is loaded on a mid-window resume. Evaluation-only runs skip scheduler construction. Schedulers that require a metric passed to `step()` need extra trainer integration.

## Read results and use TensorBoard

All paths below are relative to `<result_folder>/<experiment_name>/`.

| Path | Contents |
| --- | --- |
| `config.yaml` | A snapshot of the Python config used for the run. |
| `logs/train.csv` | Training loss and metrics. |
| `eval/<name>/logs/eval.csv` | Evaluation loss and metrics for the named dataset, with run window, evaluation window, epoch, and sampled counts. |
| `tensorboard/` | Event files for plotting scalar values. |
| `checkpoints/<window>/checkpoint.ckpt`, `last/checkpoint.ckpt` | Completed-window and rolling checkpoints. |
| `loss/` | Training loss curves. |
| `eval/<name>/classification/<window>/` | Per-image predictions for models with classification output. |
| `eval/<name>/images/<window>/` | Optional PNG masks and inputs, NumPy probabilities, and augmentation records. |

To export masks, enable `save_masks_as_img`, `save_masks_as_np`, or both. Use `save_masks_mode="window"` for the final evaluation in each window or `"end"` for the last scheduled window of each dataset. Segmentation AUROC uses an 8,192-bin histogram approximation. Segmentation IoU, F1, precision, and recall use the configured segmentation threshold.

From the repository root, start TensorBoard and open the URL it prints in your browser.

```sh
tensorboard --logdir results
```

In the **Scalars** tab, choose a run and look for tags such as `train/loss` and `eval/demo/seg_auroc`. Each evaluation source has its own tag prefix. During training, the step is `window_index * epochs_per_window + epoch`, using zero-based indices for both training and evaluation. An evaluation-only run uses the window index as its step. To compare several runs, point `--logdir` at their common results directory. To inspect just the example, use `--logdir results/example_cpu/tensorboard`.
