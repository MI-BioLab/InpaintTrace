import torch
from torchmetrics import Metric


class EfficientAUROC(Metric):
    """
    Memory-efficient approximation of AUROC using histogram accumulation.

    For dense segmentation tasks, where every pixel is treated as an
    independent prediction, N can easily reach hundreds of millions of
    samples, causing excessive RAM usage or out-of-memory errors.

    This metric avoids storing individual predictions by accumulating
    positive and negative score distributions into fixed-width histogram
    bins. At compute time, the ROC curve is approximated from the
    cumulative histograms.

    Implementation details:
        - Prediction scores are quantized into `num_bins` histogram bins.
        - Separate histograms are maintained for positive and negative
          targets.
        - Cumulative counts give the number of negative examples scored below
          each bin. Positive-negative pairs tied within a bin count as half a win.

    Args:
        num_bins (int):
            Number of histogram bins used to approximate the prediction
            score distribution. Larger values improve accuracy at the
            cost of slightly increased memory usage.
    """

    def __init__(self, num_bins=8192):
        super().__init__()

        self.num_bins = num_bins

        self.add_state(
            "positive_hist",
            default=torch.zeros(num_bins, dtype=torch.long),
            dist_reduce_fx="sum",
        )

        self.add_state(
            "negative_hist",
            default=torch.zeros(num_bins, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, preds, targets):
        preds = preds.detach().float()
        targets = targets.detach().long()

        bins = torch.clamp(
            (preds * self.num_bins).long(),
            0,
            self.num_bins - 1,
        )

        self.positive_hist += torch.bincount(
            bins[targets > 0],
            minlength=self.num_bins,
        )

        self.negative_hist += torch.bincount(
            bins[targets == 0],
            minlength=self.num_bins,
        )

    def compute(self):
        pos = self.positive_hist.float()
        neg = self.negative_hist.float()

        total_pos = pos.sum()
        total_neg = neg.sum()

        # Keep the prefix sum in int64 for exact counts and compatibility with
        # strict determinism on CUDA, where floating-point cumsum can fail.
        neg_below = (self.negative_hist.cumsum(dim=0) - self.negative_hist).float()

        wins = (pos * neg_below).sum()

        ties = (pos * neg).sum()

        auc_hist = (wins + 0.5 * ties) / (total_pos * total_neg)

        return auc_hist
