import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from datasets import Dataset, DatasetDict, Image as HFImage
from PIL import Image
import torch

from augmentation.pipeline.identity_pipeline import IdentityPipeline
from augmentation.pipeline.inpaint_augmentation_pipeline import (
    InpaintAugmentationPipeline,
)
from augmentation.transform.augmentation_transforms import build_joint_resize
from config.component_config import ComponentConfig
from config.experiment_config import DatasetConfig, ExecutionConfig
from data.collate_policy import StackCollate
from data.dataloader import collate_fn
from data.inpainting_dataset import InpaintingDataset
from data.setup_data import setup_experiment_datasets
from util.constants import TEST_SPLIT, TRAIN_SPLIT


class TrainingSamplesTest(unittest.TestCase):
    def setUp(self):
        image = Image.new("RGB", (43, 29), (64, 128, 192))
        mask = Image.new("L", image.size)
        mask.putpixel((7, 5), 255)
        self.split = (
            Dataset.from_dict(
                {
                    "image": [image],
                    "mask": [mask],
                    "label": [1],
                    "generator": ["generator-a"],
                    "origin_dataset": ["fixture"],
                    "image_id": ["rectangular"],
                }
            )
            .cast_column("image", HFImage())
            .cast_column("mask", HFImage())
        )

    def test_batch_keeps_pre_augmentation_height_and_width(self):
        pipeline = InpaintAugmentationPipeline(
            image_only_transforms=[],
            joint_transforms=build_joint_resize(resize_h=12, resize_w=18),
        )
        sample = InpaintingDataset(self.split, pipeline=pipeline)[0]
        batch = collate_fn([sample], StackCollate())

        self.assertEqual(batch["image"].shape[-2:], (12, 18))
        self.assertEqual(batch["mask"].shape[-2:], (12, 18))
        self.assertEqual(batch["original_size"].tolist(), [[29, 43]])

    def test_none_pipeline_matches_explicit_identity(self):
        sample = InpaintingDataset(self.split, pipeline=None)[0]
        expected = InpaintingDataset(self.split, pipeline=IdentityPipeline())[0]

        torch.testing.assert_close(sample["image"], expected["image"], rtol=0, atol=0)
        torch.testing.assert_close(sample["mask"], expected["mask"], rtol=0, atol=0)
        self.assertEqual(sample["augmentation"], [])


class SetupDatasetsTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.test_split = Dataset.from_dict({"label": [0, 1]})

    def evaluation_config(self):
        return SimpleNamespace(
            train_dataset=DatasetConfig("training", str(self.root / "absent"), []),
            test_datasets=[DatasetConfig("held_out", str(self.root), [])],
            execution=ExecutionConfig(skip_train=True),
        )

    def test_evaluation_opens_only_the_test_split(self):
        self.test_split.save_to_disk(self.root / TEST_SPLIT)
        # A DatasetDict can still list splits whose files are unavailable.
        (self.root / "dataset_dict.json").write_text(
            json.dumps({"splits": [TRAIN_SPLIT, "validation", TEST_SPLIT]}),
            encoding="utf-8",
        )
        cfg = self.evaluation_config()

        with patch.object(
            Dataset, "load_from_disk", wraps=Dataset.load_from_disk
        ) as load:
            train, tests = setup_experiment_datasets(cfg)

        load.assert_called_once()
        self.assertIsNone(train)
        test = tests["held_out"]
        self.assertTrue(test.is_test_dataset)
        self.assertEqual(len(test), 2)

    def test_evaluation_accepts_a_standalone_test_dataset(self):
        self.test_split.save_to_disk(self.root)
        train, tests = setup_experiment_datasets(self.evaluation_config())

        self.assertIsNone(train)
        self.assertEqual(len(tests["held_out"]), 2)

    def test_evaluation_rejects_a_list_in_dataset_path(self):
        cfg = self.evaluation_config()
        cfg.test_datasets[0].dataset_path = ["generator-a", "generator-b"]
        with self.assertRaisesRegex(TypeError, "'held_out'.*dataset_path.*got list"):
            setup_experiment_datasets(cfg)

    def test_evaluation_reports_a_missing_test_split(self):
        DatasetDict({TRAIN_SPLIT: self.test_split}).save_to_disk(self.root)
        with self.assertRaisesRegex(ValueError, "has no 'test' split"):
            setup_experiment_datasets(self.evaluation_config())

    def test_training_loads_only_train_and_test_without_validation_files(self):
        train_split = Dataset.from_dict({"label": [0, 1, 1]})
        train_split.save_to_disk(self.root / TRAIN_SPLIT)
        self.test_split.save_to_disk(self.root / TEST_SPLIT)
        (self.root / "dataset_dict.json").write_text(
            json.dumps({"splits": [TRAIN_SPLIT, "validation", TEST_SPLIT]}),
            encoding="utf-8",
        )
        pipeline = IdentityPipeline()
        builder = Mock(return_value=pipeline)
        cfg = SimpleNamespace(
            train_dataset=DatasetConfig("training", str(self.root), []),
            test_datasets=[DatasetConfig("held_out", str(self.root), [])],
            execution=ExecutionConfig(),
            train_dataloader=SimpleNamespace(
                train_transform=ComponentConfig(builder=builder),
            ),
        )

        with patch.object(
            Dataset, "load_from_disk", wraps=Dataset.load_from_disk
        ) as load:
            train, tests = setup_experiment_datasets(cfg)

        self.assertEqual(load.call_count, 2)
        builder.assert_called_once_with()
        self.assertIs(train.pipeline, pipeline)
        self.assertFalse(train.is_test_dataset)
        test = tests["held_out"]
        self.assertTrue(test.is_test_dataset)
        self.assertEqual((len(train), len(test)), (3, 2))

    def test_training_reports_a_missing_train_split(self):
        DatasetDict({TEST_SPLIT: self.test_split}).save_to_disk(self.root)
        cfg = SimpleNamespace(
            train_dataset=DatasetConfig("training", str(self.root), []),
            execution=ExecutionConfig(),
        )

        with self.assertRaisesRegex(ValueError, "has no 'train' split"):
            setup_experiment_datasets(cfg)

    def test_selector_reports_a_missing_field_or_empty_selection(self):
        self.test_split.save_to_disk(self.root)
        cfg = self.evaluation_config()
        spec = cfg.test_datasets[0]
        spec.selector = lambda sample: sample["unknown"] == 1
        with self.assertRaisesRegex(ValueError, "held_out.*'unknown'.*source row 0"):
            setup_experiment_datasets(cfg)
        spec.selector = lambda sample: False
        with self.assertRaisesRegex(ValueError, "held_out.*rejected all samples"):
            setup_experiment_datasets(cfg)
