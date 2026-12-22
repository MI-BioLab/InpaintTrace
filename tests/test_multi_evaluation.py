import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import albumentations as A
from lightning.fabric.strategies import DeepSpeedStrategy
from lightning.fabric.utilities.distributed import DistributedSamplerWrapper
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from PIL import Image
import torch
import yaml
from datasets import Dataset, DatasetDict, Image as HFImage

from augmentation.pipeline.identity_pipeline import IdentityPipeline
from augmentation.pipeline.image_augmentation_pipeline import ImageAugmentationPipeline
from config.component_config import ComponentConfig
from config.experiment_config import (
    DatasetConfig,
    EvaluationDatasetConfig,
    ExecutionConfig,
    ExperimentConfig,
    ModelConfig,
    OutputConfig,
    RuntimeConfig,
    SchedulerConfig,
    TestDataLoaderConfig,
    TrainDataLoaderConfig,
    TrainingConfig,
)
from data.collate_policy import StackCollate
from data.setup_data import setup_experiment_datasets
from data.dataloader import build_dataloader
from data.generator_filtered_dataset import GeneratorFilteredDataset
from data.sampler import BalancedRepeatSampler
from main import main
from model.benchmark_model import BenchmarkModel, LossOutput, ModelOutput
from train.trainer import Trainer
from train.train_utils import resolve_resume_position
from util.constants import TEST_SEED, TEST_SPLIT, TRAIN_SPLIT
from util.utils import flog
from window.setup_windows import build_experiment_windows
from window.strategy.all_generators import AllGenerators
from window.strategy.current_period import CurrentPeriod
from window.strategy.current_period_with_replay import CurrentPeriodWithReplay
from window.strategy.custom_windows import CustomWindows
from window.window import ReplaySource, Window


class TinyDetector(BenchmarkModel):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def backbone(self, batch):
        return batch.mean(dim=1, keepdim=True) * self.scale

    def postprocess(self, logits, context):
        classification = logits.mean(dim=(1, 2, 3))
        return ModelOutput(
            logits, logits.sigmoid(), classification, classification.sigmoid()
        )

    def compute_loss(self, model_output, segmentation_target, classification_target):
        logits = model_output.segmentation_logits
        return LossOutput(
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, segmentation_target
            )
        )


class StochasticDetector(TinyDetector):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.rand(()))

    def backbone(self, batch):
        return torch.nn.functional.dropout(
            super().backbone(batch), training=self.training
        )


def image_dataset(generators):
    rgb = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    real = np.zeros((8, 8), dtype=np.uint8)
    fake = real.copy()
    fake[2:6, 2:6] = 255
    dataset = Dataset.from_dict(
        {
            "image": [Image.fromarray(rgb) for _ in generators],
            "mask": [
                Image.fromarray(fake if generator else real) for generator in generators
            ],
            "generator": generators,
            "label": [int(bool(generator)) for generator in generators],
            "origin_dataset": ["fixture"] * len(generators),
            "image_id": [f"image_{index}" for index in range(len(generators))],
        }
    )
    return dataset.cast_column("image", HFImage()).cast_column("mask", HFImage())


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file, delimiter=";"))


class MultipleEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cfg = ExperimentConfig(
            experiment_name="multi",
            runtime=RuntimeConfig(accelerator="cpu", precision="32-true"),
            train_dataset=DatasetConfig(
                "training",
                str(self.root / "train_source"),
                ["a", "b"],
                window_strategy=ComponentConfig(CurrentPeriod),
            ),
            test_datasets=[
                EvaluationDatasetConfig(
                    "fixed",
                    str(self.root / "fixed"),
                    [],
                    window_strategy=ComponentConfig(
                        CustomWindows,
                        {
                            "windows": [
                                Window("fixed_0", ["", "x"]),
                                Window("fixed_1", ["", "x"]),
                            ]
                        },
                    ),
                ),
                EvaluationDatasetConfig(
                    "temporal",
                    str(self.root / "temporal"),
                    [],
                    window_strategy=ComponentConfig(
                        CustomWindows,
                        {"windows": [Window("y_only", ["", "y"])]},
                    ),
                ),
            ],
            execution=ExecutionConfig(reuse_model_weights=True),
            output=OutputConfig(
                result_folder=str(self.root / "results"),
                save_masks_as_img=True,
                save_masks_mode="end",
            ),
            train_dataloader=TrainDataLoaderConfig(
                1,
                1,
                ComponentConfig(IdentityPipeline),
                ComponentConfig(StackCollate),
            ),
            test_dataloader=TestDataLoaderConfig(class_balancing=False),
            model=ModelConfig(
                ComponentConfig(TinyDetector),
                ComponentConfig(torch.optim.SGD, {"lr": 0.01}),
            ),
            training=TrainingConfig(epochs_per_window=2),
            verbosity=set(),
        )

    def save_datasets(self):
        DatasetDict({TRAIN_SPLIT: image_dataset(["", "a", "b"])}).save_to_disk(
            self.cfg.train_dataset.dataset_path
        )
        image_dataset(["", "x", "x"]).save_to_disk(self.root / "fixed")
        DatasetDict({TEST_SPLIT: image_dataset(["", "z", "y"])}).save_to_disk(
            self.root / "temporal"
        )

    def test_training_ranks_partition_one_shuffled_sequence(self):
        self.save_datasets()
        train, _ = setup_experiment_datasets(self.cfg)
        dataset = GeneratorFilteredDataset(train, ["", "a", "b"])
        self.cfg.train_dataloader.shuffle = True
        self.cfg.train_dataloader.class_balancing = False
        self.cfg.train_dataloader.sample_multiplier = 2
        self.cfg.training.seed = 123
        for step in (0, 1):
            shared_seed = self.cfg.training.seed + step
            sequences = []
            for rank in range(2):
                torch.manual_seed(100 + rank)
                generator = torch.Generator().manual_seed(shared_seed)
                worker_generator = torch.Generator().manual_seed(
                    self.cfg.training.seed + step * 2 + rank
                )
                loader = build_dataloader(
                    self.cfg,
                    Mock(),
                    dataset,
                    sampler_generator=generator,
                    worker_generator=worker_generator,
                )
                sampler = DistributedSamplerWrapper(
                    loader.sampler, num_replicas=2, rank=rank, shuffle=False
                )
                sequences.append(list(sampler))
            interleaved = [i for pair in zip(*sequences) for i in pair]
            generator.manual_seed(shared_seed)
            self.assertEqual(interleaved, list(loader.sampler))
            self.assertCountEqual(interleaved, [0, 0, 1, 1, 2, 2])

    def test_shuffled_sampler_requires_a_generator(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit generator"):
            BalancedRepeatSampler(range(3), shuffle=True, generator=None)

    def test_deepspeed_resume_reads_native_client_state(self):
        self.cfg.execution.restart_from_last_completed_checkpoint = True
        directory = self.root / "results/multi/last/checkpoint.ckpt/checkpoint"
        directory.mkdir(parents=True)
        torch.save(
            {"window": 1, "epoch": 0, "module": {"w": torch.ones(3)}},
            directory / "mp_rank_00_model_states.pt",
        )
        fabric = Mock(strategy=Mock(spec=DeepSpeedStrategy))
        self.assertEqual(resolve_resume_position(self.cfg, fabric), (1, 1))
        fabric.load.assert_not_called()

    @patch("main.save_loss_curve")
    def test_stochastic_training_matches_after_restart(self, _):
        self.save_datasets()
        self.cfg.training.seed = 123
        self.cfg.train_dataloader.shuffle = True
        self.cfg.train_dataloader.train_transform = ComponentConfig(
            ImageAugmentationPipeline,
            {
                "image_only_transforms": [
                    A.ReplayCompose([A.RandomBrightnessContrast(p=1)])
                ]
            },
        )
        self.cfg.model.model = ComponentConfig(StochasticDetector)
        self.cfg.model.optimizer = ComponentConfig(torch.optim.Adam, {"lr": 0.01})
        self.cfg.model.scheduler = SchedulerConfig(
            ComponentConfig(torch.optim.lr_scheduler.StepLR, {"step_size": 1}),
            step_on="epoch",
        )
        initial = self.root / "initial.ckpt"
        torch.save({"model": StochasticDetector().state_dict()}, initial)
        self.cfg.execution.load_checkpoint_in_window = [str(initial)]
        main(self.cfg)
        baseline = self.root / "results/multi"
        self.cfg.experiment_name = "resumed"
        resumed = self.root / "results/resumed"
        save = Trainer.save_checkpoint

        def interrupt_after_epoch(trainer, checkpoint_path, extra_info=None):
            if extra_info == {"window": 0, "epoch": 1}:
                raise RuntimeError("interrupted before rolling checkpoint")
            save(trainer, checkpoint_path, extra_info or {})

        with patch.object(Trainer, "save_checkpoint", interrupt_after_epoch):
            with self.assertRaisesRegex(
                RuntimeError, "interrupted before rolling checkpoint"
            ):
                main(self.cfg)
        self.cfg.execution.restart_from_last_completed_checkpoint = True
        main(self.cfg)
        for path in (
            "logs/train.csv",
            "eval/fixed/logs/eval.csv",
            "eval/temporal/logs/eval.csv",
        ):
            self.assertEqual(read_rows(baseline / path), read_rows(resumed / path))
        state = "last/checkpoint.ckpt"
        torch.testing.assert_close(
            torch.load(baseline / state, weights_only=True),
            torch.load(resumed / state, weights_only=True),
            atol=0,
            rtol=0,
        )
        events = EventAccumulator(str(resumed / "tensorboard")).Reload()
        self.assertEqual(
            [event.step for event in events.Scalars("train/loss")], [0, 1, 2, 3]
        )

    @patch("main.save_loss_curve")
    def test_training_seed_changes_training_but_not_evaluation_augmentations(self, _):
        self.save_datasets()
        self.cfg.training.epochs_per_window = 1
        self.cfg.model.model = ComponentConfig(StochasticDetector)
        main(self.cfg)

        self.cfg.experiment_name = "different_train_seed"
        self.cfg.training.seed = 123
        main(self.cfg)

        def augmentation_records(run_dir):
            return {
                path.relative_to(run_dir): path.read_bytes()
                for path in run_dir.glob("eval/*/images/*/augmentation/*.yaml")
            }

        baseline = self.root / "results/multi"
        other = self.root / "results/different_train_seed"
        expected = augmentation_records(baseline)
        self.assertTrue(expected)
        self.assertEqual(augmentation_records(other), expected)

        checkpoint = "last/checkpoint.ckpt"
        baseline_weights = torch.load(baseline / checkpoint, weights_only=True)["model"]
        other_weights = torch.load(other / checkpoint, weights_only=True)["model"]
        self.assertFalse(torch.equal(baseline_weights["scale"], other_weights["scale"]))
        saved_config = yaml.safe_load(
            (other / "config.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(saved_config["training"]["seed"], self.cfg.training.seed)

    def test_schedule_validation_and_evaluation_only_checkpoint_steps(self):
        run, schedule = build_experiment_windows(self.cfg)
        self.assertEqual(len(run), 2)
        self.assertEqual([window["index"] for window in schedule["fixed"]], [0, 1])
        self.assertEqual(schedule["temporal"][0]["current_generators"], ["", "y"])
        self.assertEqual(len(schedule["temporal"]), 1)

        self.cfg.execution.skip_train = True
        self.cfg.execution.load_checkpoint_in_window = [None, None, None]
        run, schedule = build_experiment_windows(self.cfg)
        self.assertEqual(len(run), 3)
        self.assertEqual([len(windows) for windows in schedule.values()], [2, 1])

        self.cfg.test_datasets[1].name = "FIXED"
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_experiment_windows(self.cfg)
        self.cfg.test_datasets[1].name = "../other"
        with self.assertRaisesRegex(ValueError, "Invalid"):
            build_experiment_windows(self.cfg)

    @patch("main.save_loss_curve")
    def test_scheduler_resolver_uses_full_window_context_on_resume(self, _):
        self.save_datasets()
        self.cfg.train_dataset.window_strategy = ComponentConfig(
            CustomWindows,
            {"windows": [Window("first", ["", "a"]), Window("second", ["", "a", "b"])]},
        )
        self.cfg.train_dataloader.batch_size = 2
        self.cfg.train_dataloader.class_balancing = False
        self.cfg.train_dataloader.sample_multiplier = 3
        self.cfg.training.gradient_accumulation_steps = 2
        contexts = []

        def resolve_kwargs(context):
            contexts.append(context)
            return {"total_steps": context.optimizer_updates_per_window, "max_lr": 0.02}

        self.cfg.model.scheduler = SchedulerConfig(
            ComponentConfig(torch.optim.lr_scheduler.OneCycleLR, {"max_lr": 0.03}),
            step_on="optimizer_step",
            resolve_kwargs=resolve_kwargs,
        )
        main(self.cfg)
        root = self.root / "results"
        baseline_contexts = contexts.copy()
        self.assertEqual([ctx.window_index for ctx in baseline_contexts], [0, 1])
        self.assertEqual([ctx.batches_per_epoch for ctx in baseline_contexts], [3, 5])
        self.assertEqual(
            [ctx.optimizer_updates_per_window for ctx in baseline_contexts], [4, 6]
        )
        for context in baseline_contexts:
            self.assertEqual(context.nominal_effective_batch_size, 4)
            checkpoint = (
                root
                / "multi/checkpoints"
                / f"{context.window_index:03d}"
                / "checkpoint.ckpt"
            )
            state = torch.load(checkpoint, weights_only=True)
            self.assertEqual(
                state["scheduler"]["last_epoch"], context.optimizer_updates_per_window
            )
            self.assertEqual(state["optimizer"]["param_groups"][0]["max_lr"], 0.03)

        self.cfg.experiment_name = "resumed"
        save_checkpoint = Trainer.save_checkpoint

        def interrupt_after_first_epoch(trainer, checkpoint_path, extra_info=None):
            save_checkpoint(trainer, checkpoint_path, extra_info or {})
            if extra_info == {"window": 0, "epoch": 0}:
                raise InterruptedError

        with patch.object(Trainer, "save_checkpoint", interrupt_after_first_epoch):
            with self.assertRaises(InterruptedError):
                main(self.cfg)
        contexts.clear()
        self.cfg.execution.restart_from_last_completed_checkpoint = True
        main(self.cfg)
        self.assertEqual(contexts, baseline_contexts)
        self.assertEqual(
            read_rows(root / "multi/logs/train.csv"),
            read_rows(root / "resumed/logs/train.csv"),
        )
        baseline = torch.load(root / "multi/last/checkpoint.ckpt", weights_only=True)
        resumed = torch.load(root / "resumed/last/checkpoint.ckpt", weights_only=True)
        self.assertEqual(baseline.pop("scheduler"), resumed.pop("scheduler"))
        torch.testing.assert_close(baseline, resumed, atol=0, rtol=0)

        contexts.clear()
        self.cfg.experiment_name = "evaluation-only"
        self.cfg.execution = ExecutionConfig(skip_train=True)
        main(self.cfg)
        self.assertEqual(contexts, [])

    def test_evaluation_pipelines_have_independent_random_state(self):
        self.save_datasets()
        self.cfg.execution.skip_train = True
        self.cfg.train_dataset = None
        train, datasets = setup_experiment_datasets(self.cfg)
        self.assertIsNone(train)
        first, second = datasets.values()
        first.reset_evaluation_seed(TEST_SEED)
        expected = first[0]["augmentation"]
        first.reset_evaluation_seed(TEST_SEED)
        second.reset_evaluation_seed(TEST_SEED)
        _ = second[0], second[1]
        self.assertEqual(first[0]["augmentation"], expected)

    def test_custom_windows_use_explicit_generators_and_replay(self):
        windows = [
            Window("current", ["a"]),
            Window("with_replay", ["", "b"], [ReplaySource("a", 0.5)]),
            Window("again", ["a"]),
        ]
        strategy = CustomWindows(windows)
        self.assertEqual(strategy.build(["ignored"]), windows)
        self.assertEqual(strategy.build([]), windows)

    def test_window_count_mismatch_warns_and_pairs_only_available_indices(self):
        self.save_datasets()
        self.cfg.train_dataset = None
        self.cfg.execution = ExecutionConfig(
            skip_train=True,
            load_checkpoint_in_window=[None, None],
        )
        self.cfg.test_datasets[0].window_strategy = ComponentConfig(AllGenerators)
        self.cfg.test_datasets[0].timeline = ["x"]
        self.cfg.test_datasets[1].window_strategy = ComponentConfig(CurrentPeriod)
        self.cfg.test_datasets[1].timeline = ["y", "z", "unused"]
        self.cfg.verbosity.add("warning")
        with patch("main.flog", wraps=flog) as log:
            main(self.cfg)
        messages = [
            call.args[3] for call in log.call_args_list if call.args[2] == "warning"
        ]
        self.assertIn(
            "Window count mismatch for evaluation dataset 'fixed' (1 evaluation, 2 run). "
            "Later run windows will skip this dataset.",
            messages,
        )
        self.assertIn(
            "Window count mismatch for evaluation dataset 'temporal' (3 evaluation, 2 run). "
            "Extra evaluation windows will be unused.",
            messages,
        )
        root = self.root / "results/multi/eval"
        for name, indices in (("fixed", ["0"]), ("temporal", ["0", "1"])):
            rows = read_rows(root / name / "logs/eval.csv")
            self.assertEqual([row["window"] for row in rows], indices)
            self.assertEqual([row["evaluation_window"] for row in rows], indices)
            self.assertTrue(
                (root / name / "images" / f"{int(indices[-1]):03d}" / "masks").is_dir()
            )
        self.assertFalse((root / "fixed/images/001").exists())
        self.assertFalse((root / "temporal/images/002").exists())

    def test_flog_uses_global_rank_and_verbosity(self):
        self.cfg.verbosity = {"warning"}
        fabric = Mock(is_global_zero=False)
        flog(self.cfg, fabric, "warning", "hidden on nonzero ranks")
        fabric.is_global_zero = True
        flog(self.cfg, fabric, "debug", "disabled")
        flog(self.cfg, fabric, "warning", "shown on global rank zero")
        fabric.print.assert_called_once_with("shown on global rank zero")

    @patch("main.save_loss_curve")
    def test_training_selector_runs_before_window_sampling(self, _):
        self.save_datasets()
        self.assertIs(EvaluationDatasetConfig, DatasetConfig)
        self.cfg.train_dataset.selector = lambda sample: sample["generator"] != "a"
        self.cfg.train_dataset.window_strategy = ComponentConfig(
            CurrentPeriodWithReplay, {"replay_fraction_fn": lambda index, count: 1.0}
        )
        self.cfg.training.epochs_per_window = 1
        self.cfg.train_dataloader.sample_multiplier = 2
        self.cfg.train_dataloader.class_balancing = False
        main(self.cfg)
        results = self.root / "results/multi"
        rows = read_rows(results / "logs/train.csv")
        self.assertEqual([row["num_batches"] for row in rows], ["2", "4"])
        self.assertTrue((results / "checkpoints/001/checkpoint.ckpt").is_file())

        self.cfg.execution.skip_train = True
        self.cfg.execution.restart_from_last_window = True
        self.assertEqual(len(build_experiment_windows(self.cfg)[0]), 2)

    def test_selector_uses_metadata_and_preserves_source_indices(self):
        path = self.root / "fixed"
        image_dataset(["", "x", "z", "z"]).save_to_disk(path)
        self.cfg.execution.skip_train = True
        evaluation = self.cfg.test_datasets[0]
        self.cfg.test_datasets = [evaluation]

        def keep_selected(sample):
            self.assertNotIn("image", sample)
            self.assertNotIn("mask", sample)
            return sample["image_id"] in {"image_1", "image_3"}

        evaluation.selector = keep_selected
        with patch.object(
            HFImage,
            "decode_example",
            side_effect=AssertionError("decoded a pixel column"),
        ):
            _, tests = setup_experiment_datasets(self.cfg)
        selected = tests["fixed"]
        self.assertEqual(selected.source_size, 4)
        self.assertEqual(
            [selected.get_generator(i) for i in range(len(selected))], ["x", "z"]
        )
        self.assertEqual([selected[i]["index"] for i in range(len(selected))], [1, 3])

    def test_repeated_source_has_independent_selection_and_windows(self):
        path = self.root / "shared"
        image_dataset(["", "x", "x", "z"]).save_to_disk(path)
        self.cfg.execution = ExecutionConfig(skip_train=True)
        self.cfg.test_datasets = [
            DatasetConfig(
                "broad",
                str(path),
                ["x", "z"],
                selector=lambda sample: sample["image_id"] != "image_2",
            ),
            DatasetConfig(
                "focused",
                str(path),
                ["x"],
                window_strategy=ComponentConfig(CurrentPeriod),
                selector=lambda sample: sample["image_id"] != "image_1",
            ),
        ]
        with patch.object(
            Dataset, "load_from_disk", wraps=Dataset.load_from_disk
        ) as load:
            main(self.cfg)
        load.assert_called_once()

        root = self.root / "results/multi/eval"
        for name, window, ids in (
            ("broad", "0", ["image_0", "image_1", "image_3"]),
            ("focused", "0", ["image_0", "image_2"]),
        ):
            log = read_rows(root / name / "logs/eval.csv")[0]
            self.assertEqual(log["evaluation_window"], window)
            self.assertEqual(int(log["samples"]), len(ids))
            predictions = read_rows(root / name / "classification/0/window_000.csv")
            self.assertEqual([row["image_id"] for row in predictions], ids)

    def test_run_requires_explicit_dataset_roles(self):
        self.cfg.train_dataset = None
        with self.assertRaisesRegex(ValueError, "requires train_dataset"):
            build_experiment_windows(self.cfg)
        self.cfg.test_datasets = []
        with self.assertRaisesRegex(ValueError, "at least one evaluation dataset"):
            build_experiment_windows(self.cfg)

    def test_worker_seeds_repeat_between_passes(self):
        self.save_datasets()
        self.cfg.train_dataset = None
        self.cfg.execution = ExecutionConfig(
            skip_train=True,
            load_checkpoint_in_window=[None, None],
        )
        self.cfg.output.save_masks_mode = "window"
        self.cfg.test_dataloader = TestDataLoaderConfig(
            num_workers=1,
            class_balancing=False,
        )
        self.cfg.test_datasets[0].selector = (
            lambda sample: sample["image_id"] != "image_2"
        )
        main(self.cfg)
        images = self.root / "results/multi/eval/fixed/images"
        expected = sorted(
            path.read_bytes() for path in (images / "000/augmentation").glob("*.yaml")
        )
        actual = sorted(
            path.read_bytes() for path in (images / "001/augmentation").glob("*.yaml")
        )
        self.assertEqual(len(expected), 2)
        self.assertEqual(actual, expected)

    def test_single_evaluation_uses_its_named_output_paths(self):
        self.save_datasets()
        self.cfg.train_dataset = None
        self.cfg.execution = ExecutionConfig(skip_train=True)
        self.cfg.test_datasets = self.cfg.test_datasets[:1]
        main(self.cfg)
        run_dir = self.root / "results" / "multi" / "eval" / "fixed"
        rows = read_rows(run_dir / "logs" / "eval.csv")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["evaluation_window"], "0")
        self.assertTrue((run_dir / "images/000/masks").is_dir())
        self.assertTrue((run_dir / "classification/0/window_000.csv").is_file())

    def test_long_image_id_exports_use_one_bounded_stem(self):
        long_id = "test/openimages/" + "mixed_powerpaint_hdpainter_" * 14 + "image.png"
        fixture = image_dataset(["", "x"]).remove_columns("image_id")
        fixture.add_column("image_id", ["short.png", long_id]).save_to_disk(
            self.root / "fixed"
        )
        self.cfg.train_dataset = None
        self.cfg.execution = ExecutionConfig(skip_train=True)
        self.cfg.test_datasets = self.cfg.test_datasets[:1]
        self.cfg.test_datasets[0].timeline = ["x"]
        self.cfg.test_datasets[0].window_strategy = ComponentConfig(AllGenerators)
        self.cfg.output.save_masks_as_np = True
        self.cfg.verbosity.add("warning")
        with patch("train.trainer.flog", wraps=flog) as log:
            main(self.cfg)

        root = self.root / "results/multi/eval/fixed/images/000"
        self.assertTrue((root / "augmentation/short_0.yaml").is_file())
        metadata_paths = list((root / "augmentation").glob("*_1.yaml"))
        self.assertEqual(len(metadata_paths), 1)
        metadata = metadata_paths[0]
        warnings = [
            call.args[3] for call in log.call_args_list if call.args[2] == "warning"
        ]
        self.assertEqual(len(warnings), 1)
        original_stem = Path(long_id.replace("/", "_")).stem
        self.assertIn(str(metadata.parent / f"{original_stem}_1.yaml"), warnings[0])
        self.assertIn(str(metadata), warnings[0])
        self.assertEqual(yaml.safe_load(metadata.read_text())["image_id"], long_id)
        stem = metadata.stem
        for suffix in ("_image.png", "_prob.png", "_pred.png", "_target.png"):
            self.assertTrue((root / "masks" / f"{stem}{suffix}").is_file())
        self.assertTrue((root / "np_masks" / f"{stem}.npy").is_file())

    def test_empty_evaluation_window_identifies_the_dataset(self):
        image_dataset(["other"]).save_to_disk(self.root / "fixed")
        self.cfg.train_dataset = None
        self.cfg.execution.skip_train = True
        self.cfg.test_datasets = self.cfg.test_datasets[:1]
        with self.assertRaisesRegex(ValueError, "'fixed' has no samples in window 0"):
            main(self.cfg)

    def test_selector_can_leave_a_training_window_empty(self):
        self.save_datasets()
        self.cfg.train_dataset.selector = lambda sample: sample["generator"] == "b"
        with self.assertRaisesRegex(
            ValueError, "Training window 0 has no eligible samples"
        ):
            main(self.cfg)

    @patch("main.save_loss_curve")
    def test_training_evaluates_both_datasets_and_replaces_rows_on_resume(self, _):
        self.save_datasets()
        main(self.cfg)
        run_dir = self.root / "results" / "multi"
        fixed_dir = run_dir / "eval" / "fixed"
        temporal_dir = run_dir / "eval" / "temporal"
        fixed_log = fixed_dir / "logs" / "eval.csv"
        temporal_log = temporal_dir / "logs" / "eval.csv"
        fixed_rows = read_rows(fixed_log)
        temporal_rows = read_rows(temporal_log)
        self.assertEqual(
            [(r["window"], r["epoch"]) for r in fixed_rows],
            [("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")],
        )
        self.assertEqual([r["evaluation_window"] for r in temporal_rows], ["0", "0"])
        self.assertEqual({r["samples"] for r in fixed_rows}, {"3"})
        self.assertEqual({r["positive_images"] for r in temporal_rows}, {"1"})
        self.assertFalse((fixed_dir / "images" / "000").exists())
        self.assertTrue((fixed_dir / "images" / "001" / "masks").is_dir())
        self.assertTrue((temporal_dir / "images" / "000" / "masks").is_dir())
        self.assertEqual(
            len(read_rows(temporal_dir / "classification/0/window_000.csv")), 2
        )
        self.assertFalse((run_dir / "logs" / "eval.csv").exists())
        checkpoint = run_dir / "checkpoints" / "000" / "checkpoint.ckpt"
        self.assertTrue(checkpoint.is_file())

        # Replay the final epoch before advancing to the next window.
        completed = torch.load(checkpoint, weights_only=True)
        completed.update(window=0, epoch=0)
        torch.save(completed, run_dir / "last" / "checkpoint.ckpt")
        self.cfg.execution.restart_from_last_completed_checkpoint = True
        main(self.cfg)
        self.assertEqual(len(read_rows(fixed_log)), 4)
        self.assertEqual(len(read_rows(temporal_log)), 2)

        self.cfg.experiment_name = "evaluation-only"
        self.cfg.execution = ExecutionConfig(
            skip_train=True,
            load_checkpoint_in_window=[str(checkpoint)],
        )
        self.cfg.train_dataset = None
        main(self.cfg)
        eval_dir = self.root / "results" / "evaluation-only" / "eval"
        for name in ("fixed", "temporal"):
            rows = read_rows(eval_dir / name / "logs" / "eval.csv")
            self.assertEqual(
                [(row["window"], row["epoch"]) for row in rows], [("0", "")]
            )

    @patch("main.save_loss_curve")
    def test_failure_does_not_checkpoint_a_partially_evaluated_epoch(self, _):
        self.save_datasets()
        evaluate = Trainer.evaluate

        def fail_second(trainer, loader, **kwargs):
            if len(loader.dataset) == 2:
                raise RuntimeError("evaluation interrupted")
            return evaluate(trainer, loader, **kwargs)

        with patch.object(Trainer, "evaluate", fail_second):
            with self.assertRaisesRegex(RuntimeError, "evaluation interrupted"):
                main(self.cfg)

        run_dir = self.root / "results" / "multi"
        self.assertFalse((run_dir / "last" / "checkpoint.ckpt").exists())
        self.assertEqual(
            read_rows(run_dir / "eval" / "fixed" / "logs" / "eval.csv"), []
        )
