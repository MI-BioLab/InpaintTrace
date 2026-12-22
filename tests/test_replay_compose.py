import unittest

import albumentations as A
import numpy as np

from augmentation.transform.replay_compose_new import ReplayComposeNew


class ReplayComposeTests(unittest.TestCase):
    def test_seedless_replay_record_reuses_saved_decisions(self):
        image = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
        pipeline = ReplayComposeNew([A.HorizontalFlip(p=0.5)], seed=123)
        transformed = pipeline(image=image)
        self.assertFalse(np.array_equal(transformed["image"], image))

        replayed = ReplayComposeNew.replay(transformed["replay"], image=image)
        np.testing.assert_array_equal(replayed["image"], transformed["image"])

    def test_pipeline_serialization_preserves_explicit_seed(self):
        pipeline = ReplayComposeNew([A.HorizontalFlip(p=0.5)], seed=123)
        restored = A.from_dict(A.to_dict(pipeline))
        self.assertEqual(restored.seed, 123)
