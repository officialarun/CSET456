"""Figures written to output/."""

import statistics

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter

from data import NUM_CLASSES, generate_spirals
from experiment import LAYOUTS, PRIMARY_LEARNING_RATE, SEEDS, TARGETS
from model import count_parameters, layout_name

# Colour-blind-checked categorical palette, assigned in fixed order.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
INK = "#191919"
MUTED = "#666666"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "font.size": 9,
})

percent = FuncFormatter(lambda value, _: f"{value:.0%}")


def save(figure, path):
    # No version metadata, so unchanged figures stay byte-identical between runs.
    figure.savefig(path, metadata={"Software": None})
    plt.close(figure)


def plot_dataset(output_dir):
    x, y = generate_spirals()
    figure, axis = plt.subplots(figsize=(4.5, 4.5))
    for label in range(NUM_CLASSES):
        points = x[y == label]
        axis.scatter(points[:, 0], points[:, 1], s=9, color=COLORS[label],
                     marker=MARKERS[label], linewidths=0, label=f"class {label}")
    axis.set_aspect("equal")
    axis.set_title("Three-class spiral dataset")
    axis.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(figure, output_dir / "dataset.png")


def plot_validation_accuracy(histories, output_dir):
    """Median validation accuracy over seeds, per layout."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [(axes[0], 80, (0.3, 1.0), "First 80 epochs"),
              (axes[1], None, (0.85, 1.0), "All epochs, zoomed on 85-100%")]

    for axis, last_epoch, limits, title in panels:
        for color, layout in zip(COLORS, LAYOUTS):
            name = layout_name(layout)
            curves = np.array([
                [row["val_accuracy"] for row in histories[(PRIMARY_LEARNING_RATE, name, seed)]]
                for seed in SEEDS
            ])
            median = np.median(curves, axis=0)[:last_epoch]
            axis.plot(np.arange(1, len(median) + 1), median, color=color,
                      linewidth=1.6 if last_epoch else 1.0, label=name)
        for target in TARGETS:
            if limits[0] < target:
                axis.axhline(target, color=MUTED, linewidth=0.7, linestyle=":")
        axis.set_ylim(*limits)
        axis.set_title(title)
        axis.set_xlabel("epoch")
        axis.yaxis.set_major_formatter(percent)

    axes[0].set_ylabel("validation accuracy (median of 10 seeds)")
    axes[0].legend(title="hidden layers", loc="lower right")
    save(figure, output_dir / "validation_accuracy.png")


def plot_time_to_target(runs, output_dir):
    """Every seed as a dot, the median as a bar; epochs on top, seconds below."""
    primary = [r for r in runs if r["learning_rate"] == PRIMARY_LEARNING_RATE]
    figure, axes = plt.subplots(2, len(TARGETS), figsize=(10, 6), sharey="row")

    for row, (measure, label) in enumerate([("epochs", "epochs to target"),
                                            ("seconds", "training seconds to target")]):
        for column, target in enumerate(TARGETS):
            axis = axes[row][column]
            for position, (color, layout) in enumerate(zip(COLORS, LAYOUTS)):
                values = [
                    r[f"{measure}_to_{round(target * 100)}"]
                    for r in primary if r["layout"] == layout_name(layout)
                ]
                reached = [v for v in values if v is not None]
                if reached:
                    offsets = np.linspace(-0.18, 0.18, len(reached))
                    axis.scatter(position + offsets, reached, s=18, color=color, linewidths=0)
                if len(reached) == len(values):
                    axis.hlines(statistics.median(reached), position - 0.3, position + 0.3,
                                color=INK, linewidth=1.5)
                else:
                    axis.annotate(f"{len(values) - len(reached)} missed",
                                  (position, 0.97), xycoords=("data", "axes fraction"),
                                  ha="center", va="top", color=INK, fontsize=8)
            axis.set_xticks(range(len(LAYOUTS)), [layout_name(l) for l in LAYOUTS],
                            rotation=30, ha="right")
            axis.grid(axis="x", visible=False)
            if row == 0:
                axis.set_title(f"{target:.0%} validation accuracy")
        axes[row][0].set_ylabel(label)
        axes[row][0].set_ylim(bottom=0)

    figure.suptitle(f"Time to reach each target (dots: seeds, line: median, "
                    f"learning rate {PRIMARY_LEARNING_RATE})", color=INK)
    figure.tight_layout()
    save(figure, output_dir / "time_to_target.png")


@torch.no_grad()
def plot_decision_boundaries(models, splits, output_dir):
    """Regions learned by the seed-0 model of each layout, with test points."""
    grid = np.linspace(-2.2, 2.2, 300)
    xx, yy = np.meshgrid(grid, grid)
    mesh = torch.tensor(np.column_stack([xx.ravel(), yy.ravel()]), dtype=torch.float32)

    figure, axes = plt.subplots(1, len(LAYOUTS), figsize=(12, 3.4), sharey=True)
    for axis, layout in zip(axes, LAYOUTS):
        model = models[(PRIMARY_LEARNING_RATE, layout_name(layout), 0)]
        regions = model(mesh).argmax(dim=1).reshape(xx.shape).numpy()
        axis.pcolormesh(xx, yy, regions, cmap=ListedColormap(COLORS[:NUM_CLASSES]),
                        vmin=0, vmax=NUM_CLASSES - 1, alpha=0.25, shading="auto",
                        rasterized=True)
        for label in range(NUM_CLASSES):
            points = splits.x_test[splits.y_test == label]
            axis.scatter(points[:, 0], points[:, 1], s=10, color=COLORS[label],
                         marker=MARKERS[label], edgecolors=INK, linewidths=0.3,
                         label=f"class {label}")
        axis.set_aspect("equal")
        axis.grid(False)
        axis.set_title(f"{layout_name(layout)}  ({count_parameters(model)} parameters)")

    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(figure, output_dir / "decision_boundaries.png")


def make_plots(runs, histories, models, splits, output_dir):
    plot_dataset(output_dir)
    plot_validation_accuracy(histories, output_dir)
    plot_time_to_target(runs, output_dir)
    plot_decision_boundaries(models, splits, output_dir)
