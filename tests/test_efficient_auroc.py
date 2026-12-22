import unittest

import torch
from torchmetrics.functional.classification import binary_auroc

from metric.efficient_auroc import EfficientAUROC


class EfficientAUROCTests(unittest.TestCase):
    def test_histogram_matches_exact_auroc_when_bins_preserve_score_order(self):
        scores = torch.tensor([0.0, 0.25, 0.5, 0.5, 0.625, 0.75, 1.0])
        targets = torch.tensor([0, 1, 1, 0, 1, 0, 1])
        metric = EfficientAUROC(num_bins=8)
        metric.update(scores[:3], targets[:3])
        metric.update(scores[3:], targets[3:])

        torch.testing.assert_close(metric.compute(), binary_auroc(scores, targets))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_histogram_auroc_with_strict_cuda_determinism(self):
        previous_mode = torch.get_deterministic_debug_mode()
        try:
            torch.use_deterministic_algorithms(True)
            auroc = EfficientAUROC().to("cuda")
            auroc.update(
                torch.tensor([0.75, 0.25], device="cuda"),
                torch.tensor([1, 0], device="cuda"),
            )
            auroc.update(
                torch.tensor([0.25, 0.75], device="cuda"),
                torch.tensor([1, 1], device="cuda"),
            )

            # Two positives beat the negative, and the third ties it.
            self.assertAlmostEqual(auroc.compute().item(), 2.5 / 3)
        finally:
            torch.set_deterministic_debug_mode(previous_mode)
