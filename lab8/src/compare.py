"""Lab 7 (LSTM) against Lab 8 (DistilBERT): tables and figures."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from data import LABELS
from plots import COLORS, INK, MARKERS, save, thousands

NAMES = ["LSTM", "DistilBERT"]


def read_summary(output_dir):
    with open(output_dir / "summary.csv", newline="") as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def quality_table(summaries):
    rows = []
    for name, summary in summaries.items():
        for r in summary:
            rows.append({"model": name, "train_size": int(r["train_size"]), "seeds": int(r["seeds"]),
                         **{k: r[k] for k in ("macro_f1_mean", "macro_f1_std",
                                              "micro_f1_mean", "micro_f1_std")},
                         **{f"f1_{label}": r[f"f1_{label}"] for label in LABELS}})
    return rows


def computation_table(summaries, costs):
    """One row per measure, one column per model; training figures at the largest size."""
    largest = {name: max(s, key=lambda r: r["train_size"]) for name, s in summaries.items()}
    measures = [
        ("parameters", "parameters", costs),
        ("size_on_disk_mb", "size_on_disk_mb", costs),
        ("training_seconds", "train_seconds", largest),
        ("epochs_run", "epochs_run", largest),
        ("training_issues_per_second", "examples_per_second", largest),
        ("training_peak_gpu_mb", "peak_gpu_mb", largest),
        ("inference_issues_per_second_gpu", "gpu_issues_per_second", costs),
        ("inference_issues_per_second_gpu_fp16", "gpu_issues_per_second_fp16", costs),
        ("inference_peak_gpu_mb", "inference_peak_gpu_mb", costs),
        ("latency_ms_gpu", "gpu_latency_ms", costs),
        ("latency_ms_cpu", "cpu_latency_ms", costs),
    ]
    rows = []
    for title, key, source in measures:
        lstm, bert = source["LSTM"][key], source["DistilBERT"][key]
        rows.append({"measure": title, "LSTM": lstm, "DistilBERT": bert,
                     "DistilBERT_over_LSTM": bert / lstm})
    return rows


def plot_f1_vs_size(summaries, path):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for axis, (key, title) in zip(axes, [("macro_f1", "macro-F1"), ("micro_f1", "micro-F1")]):
        sizes = []
        for color, marker, name in zip(COLORS, MARKERS, NAMES):
            summary = summaries[name]
            sizes = [r["train_size"] for r in summary]
            axis.errorbar(sizes, [r[f"{key}_mean"] for r in summary],
                          yerr=[r[f"{key}_std"] for r in summary], color=color, marker=marker,
                          markersize=6, linewidth=1.8, capsize=3, label=name)
        axis.set_xscale("log")
        axis.xaxis.set_major_locator(FixedLocator(sizes))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_major_formatter(thousands)
        axis.set_title(f"test {title}")
        axis.set_xlabel("training issues (log scale)")
    axes[0].legend()
    save(figure, path)


def plot_per_class(summaries, path):
    figure, axis = plt.subplots(figsize=(6.5, 3.5))
    positions, width = np.arange(len(LABELS)), 0.36
    for offset, color, name in zip((-width / 2, width / 2), COLORS, NAMES):
        row = max(summaries[name], key=lambda r: r["train_size"])
        values = [row[f"f1_{label}"] for label in LABELS]
        bars = axis.bar(positions + offset, values, width - 0.02, color=color, label=name)
        axis.bar_label(bars, fmt="%.2f", padding=2, color=INK, fontsize=8)
    axis.set_xticks(positions, LABELS)
    axis.set_ylim(0, 1.1)
    axis.grid(axis="x", visible=False)
    axis.set_ylabel("test F1")
    axis.set_title("F1 by class (100K training issues)")
    axis.legend(loc="upper right", ncols=2)
    save(figure, path)


def plot_computation(table, path):
    """One small panel per measure, since the units differ."""
    panels = [("parameters", "parameters (millions)", 1e-6),
              ("size_on_disk_mb", "size on disk (MB)", 1),
              ("training_seconds", "training time, 100K (min)", 1 / 60),
              ("training_peak_gpu_mb", "training peak GPU (GB)", 1 / 1024),
              ("inference_issues_per_second_gpu", "GPU throughput, fp32 (issues/s)", 1),
              ("latency_ms_gpu", "GPU latency, 1 issue (ms)", 1),
              ("latency_ms_cpu", "CPU latency, 1 issue (ms)", 1),
              ("inference_peak_gpu_mb", "inference peak GPU (MB)", 1)]
    by_measure = {r["measure"]: r for r in table}
    figure, axes = plt.subplots(2, 4, figsize=(11, 5))
    for axis, (key, title, scale) in zip(axes.flat, panels):
        values = [by_measure[key][name] * scale for name in NAMES]
        bars = axis.bar(NAMES, values, 0.6, color=COLORS[:2])
        axis.bar_label(bars, labels=[f"{v:,.0f}" if v >= 100 else f"{v:.1f}" for v in values],
                       padding=2, color=INK, fontsize=8)
        axis.set_ylim(0, max(values) * 1.18)
        axis.set_title(title, fontsize=9)
        axis.grid(axis="x", visible=False)
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
    figure.tight_layout()
    save(figure, path)


def compare(lstm_output, bert_output):
    outputs = {"LSTM": lstm_output, "DistilBERT": bert_output}
    summaries = {name: read_summary(path) for name, path in outputs.items()}
    costs = {name: json.loads((path / "computation.json").read_text())
             for name, path in outputs.items()}

    quality = quality_table(summaries)
    computation = computation_table(summaries, costs)
    write_csv(bert_output / "comparison_quality.csv", quality)
    write_csv(bert_output / "comparison_computation.csv", computation)

    plot_f1_vs_size(summaries, bert_output / "compare_f1_vs_size.png")
    plot_per_class(summaries, bert_output / "compare_per_class_f1.png")
    plot_computation(computation, bert_output / "compare_computation.png")

    print(f"\n{'measure':<38} {'LSTM':>14} {'DistilBERT':>14} {'ratio':>7}")
    for r in computation:
        print(f"{r['measure']:<38} {r['LSTM']:>14,.1f} {r['DistilBERT']:>14,.1f} "
              f"{r['DistilBERT_over_LSTM']:>7.2f}")
