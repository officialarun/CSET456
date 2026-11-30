"""Figures for one model's results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from data import LABELS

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

thousands = FuncFormatter(lambda value, _: f"{value / 1000:g}K")


def save(figure, path):
    figure.savefig(path, metadata={"Software": None})
    plt.close(figure)


def plot_validation_curves(runs, title, path):
    """Validation macro F1 per epoch (mean over seeds still training)."""
    figure, axis = plt.subplots(figsize=(5.5, 3.5))
    for color, marker, size in zip(COLORS, MARKERS, sorted({r["train_size"] for r in runs})):
        histories = [r["history"] for r in runs if r["train_size"] == size]
        # Only epochs that every seed reached, so the mean is over the same seeds.
        epochs = min(len(h) for h in histories)
        mean = [np.mean([h[e]["val_macro_f1"] for h in histories]) for e in range(epochs)]
        axis.plot(range(1, epochs + 1), mean, color=color, marker=marker, markersize=5,
                  linewidth=1.8, label=f"{size // 1000}K issues")
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation macro-F1")
    axis.xaxis.get_major_locator().set_params(integer=True)
    axis.set_title(title)
    axis.legend(title="training set")
    save(figure, path)


def plot_confusion(runs, title, path):
    """Row-normalised confusion matrix at the largest training size, seed 0."""
    run = max((r for r in runs if r["seed"] == 0), key=lambda r: r["train_size"])
    counts = np.array(run["test"]["confusion"], dtype=float)
    shares = counts / counts.sum(axis=1, keepdims=True)

    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#123f73"])
    axis.imshow(shares, cmap=ramp, vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            axis.text(j, i, f"{shares[i, j]:.0%}", ha="center", va="center",
                      color="#ffffff" if shares[i, j] > 0.45 else INK)
    axis.set_xticks(range(len(LABELS)), LABELS, rotation=30, ha="right")
    axis.set_yticks(range(len(LABELS)), LABELS)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.grid(False)
    axis.set_title(f"{title}\n({run['train_size'] // 1000}K training issues, seed 0)")
    save(figure, path)
