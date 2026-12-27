"""Plot the InpaintTrace training and evaluation CSVs, one figure per period."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

REPOSITORY = Path(__file__).resolve().parents[1]
REFERENCE_DIR = Path.home() / "Downloads" / "results" / "results"
ESTIMATED_MODEL = "mesorch_estimated"
OUTPUT_DIR = REPOSITORY / "results" / "mesorch_figures"

# Metric and axes
METRIC = "seg_f1"
METRIC_LABELS = {
    "loss": "Loss",
    "seg_iou": "IoU",
    "seg_acc": "Accuracy",
    "seg_precision": "Precision",
    "seg_recall": "Recall",
    "seg_f1": "F1",
    "seg_auroc": "AUROC",
}
Y_LIMITS = {"seg_f1": (0.0, 1.0)}
Y_TICK_FORMAT = "%.2f"
X_LABEL = r"Temporal window ($w_j$)"
WINDOW_LABEL = "{window}"
X_PADDING = 0.5
PERIOD_TITLES = {"past": "Past period", "next": "Next period", "whole": "Whole period"}

# Order, display names and colors shared across the three figures
MODELS = {
    "sparsevit": ("SparseViT", "#0072B2"),
    "mesorch_p": ("Mesorch-P", "#009E73"),
    ESTIMATED_MODEL: ("Mesorch", "#A14693"),
    "mvssnet_casia": ("MVSSNet CASIAv2", "#D55E00"),
    "mvssnet_defacto": ("MVSSNet DEFACTO-84k", "#596579"),
}

# Figure, line and legend styling
FIGURE_SIZE = (12, 5.4)
OUTPUT_FORMAT = "pdf"
OUTPUT_DPI = 220
PDF_FONT_TYPE = 42  # Embed TrueType fonts for selectable PDF text.
FIGURE_COLOR = "#FFFFFF"
PLOT_COLOR = "#FFFFFF"
TEXT_COLOR = "#172435"
SPINE_COLOR = "#93A1B3"
GRID_COLOR = "#E1E7EF"
DIVIDER_COLOR = "#A5B1C0"
GRID_WIDTH = 0.7
DIVIDER_WIDTH = 1.0
DIVIDER_STYLE = "-"
FONT_FAMILY = "DejaVu Sans"
TITLE_SIZE = 19
AXIS_LABEL_SIZE = 12
TICK_SIZE = 10
LEGEND_SIZE = 10
LINE_WIDTH = 2.0
CHECKPOINT_MARKER = None
MARKER_SIZE = 3.0
TRAIN_STYLE = "-"
EVAL_STYLE = (0, (5, 2.5))
TRAIN_LABEL = "Training"
EVAL_LABEL = "Past evaluation"
LAYOUT = {"left": 0.09, "right": 0.98, "bottom": 0.14, "top": 0.77}
TITLE_Y = 0.966
MODEL_LEGEND_Y = 0.902
SPLIT_LEGEND_Y = 0.846
LEGEND_LINE_LENGTH = 2.6
LEGEND_COLUMN_SPACING = 1.4
SHOW_GRID = True


def read_curve(csv_path):
    """Return one metric value per checkpoint, ordered by global training step."""
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        missing = {"step", "window", METRIC} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{csv_path}: missing columns {', '.join(sorted(missing))}"
            )
        rows = sorted(
            (int(row["step"]), int(row["window"]), float(row[METRIC])) for row in reader
        )
    if not rows or len({step for step, _, _ in rows}) != len(rows):
        raise ValueError(f"{csv_path}: expected a nonempty curve with unique steps")
    return rows


def load_curves(reference_dir, estimated_dir):
    curves = {}
    for model in MODELS:
        root = estimated_dir if model == ESTIMATED_MODEL else reference_dir / model
        curves[model] = {"train": read_curve(root / "train.csv")}
        for period in PERIOD_TITLES:
            curves[model][period] = read_curve(root / period / "eval.csv")
    return curves


def plot_period(period, curves, output_dir):
    show_training = period == "past"
    first_model = next(iter(curves))
    windows_by_step = [
        (step, window) for step, window, _ in curves[first_model][period]
    ]
    windows = list(dict.fromkeys(window for _, window in windows_by_step))
    if not show_training:
        windows = windows[:-1]
    if not windows:
        raise ValueError(f"{period}: no windows to plot")
    steps_by_window = {
        window: [step for step, row_window in windows_by_step if row_window == window]
        for window in windows
    }
    expected = [(step, window) for step, window in windows_by_step if window in windows]

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, facecolor=FIGURE_COLOR)
    fig.subplots_adjust(**LAYOUT)
    ax.set_facecolor(PLOT_COLOR)
    ax.set_axisbelow(True)
    if SHOW_GRID:
        ax.grid(axis="y", color=GRID_COLOR, linewidth=GRID_WIDTH)
    for left, right in zip(windows, windows[1:]):
        boundary = (steps_by_window[left][-1] + steps_by_window[right][0]) / 2
        ax.axvline(
            boundary,
            color=DIVIDER_COLOR,
            linewidth=DIVIDER_WIDTH,
            linestyle=DIVIDER_STYLE,
        )

    series = (
        (("train", TRAIN_STYLE), (period, EVAL_STYLE))
        if show_training
        else ((period, EVAL_STYLE),)
    )
    for model, (_, color) in MODELS.items():
        for split, style in series:
            rows = [
                (step, window, value)
                for step, window, value in curves[model][split]
                if window in windows
            ]
            if [(step, window) for step, window, _ in rows] != expected:
                raise ValueError(
                    f"{model} / {split}: checkpoint steps or windows do not match"
                )
            # Leave a gap where the source CSV records a non-finite value.
            ax.plot(
                [step for step, _, _ in rows],
                [value if math.isfinite(value) else math.nan for _, _, value in rows],
                color=color,
                linestyle=style,
                linewidth=LINE_WIDTH,
                marker=CHECKPOINT_MARKER,
                markersize=MARKER_SIZE,
            )

    ax.set_xlim(expected[0][0] - X_PADDING, expected[-1][0] + X_PADDING)
    ax.set_xticks(
        [(steps_by_window[w][0] + steps_by_window[w][-1]) / 2 for w in windows],
        [WINDOW_LABEL.format(window=w) for w in windows],
    )
    ax.set_ylim(Y_LIMITS.get(METRIC))
    ax.yaxis.set_major_formatter(FormatStrFormatter(Y_TICK_FORMAT))
    ax.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel(METRIC_LABELS.get(METRIC, METRIC), fontsize=AXIS_LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE, color=SPINE_COLOR)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE_COLOR)

    fig.suptitle(
        PERIOD_TITLES[period], fontsize=TITLE_SIZE, fontweight="bold", y=TITLE_Y
    )
    legend_options = {
        "loc": "upper center",
        "frameon": False,
        "fontsize": LEGEND_SIZE,
        "handlelength": LEGEND_LINE_LENGTH,
        "columnspacing": LEGEND_COLUMN_SPACING,
    }
    fig.legend(
        handles=[
            Line2D([], [], color=color, lw=LINE_WIDTH, label=label)
            for label, color in MODELS.values()
        ],
        bbox_to_anchor=(0.5, MODEL_LEGEND_Y),
        ncol=len(MODELS),
        **legend_options,
    )
    if show_training:
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color=TEXT_COLOR,
                    lw=LINE_WIDTH,
                    linestyle=style,
                    label=label,
                )
                for style, label in (
                    (TRAIN_STYLE, TRAIN_LABEL),
                    (EVAL_STYLE, EVAL_LABEL),
                )
            ],
            bbox_to_anchor=(0.5, SPLIT_LEGEND_Y),
            ncol=2,
            **legend_options,
        )

    destination = output_dir / f"{period}_{METRIC}.{OUTPUT_FORMAT}"
    fig.savefig(destination, dpi=OUTPUT_DPI)
    plt.close(fig)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=REFERENCE_DIR,
        help="directory containing the measured model folders",
    )
    parser.add_argument(
        "--estimated-dir",
        type=Path,
        help="full Mesorch estimate folder (defaults to mesorch_estimated beside the references)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="destination for the three figures",
    )
    args = parser.parse_args()
    estimated_dir = args.estimated_dir or args.reference_dir / ESTIMATED_MODEL
    if args.estimated_dir is None and not estimated_dir.is_dir():
        estimated_dir = REPOSITORY / "results" / ESTIMATED_MODEL

    curves = load_curves(args.reference_dir, estimated_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.family": FONT_FAMILY,
            "pdf.fonttype": PDF_FONT_TYPE,
            "text.color": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.labelcolor": TEXT_COLOR,
            "ytick.labelcolor": TEXT_COLOR,
        }
    ):
        for period in PERIOD_TITLES:
            print(plot_period(period, curves, args.output_dir))


if __name__ == "__main__":
    main()
