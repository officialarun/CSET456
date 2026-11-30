"""Every layout x seed x learning rate, written out as CSV tables."""

import csv
import statistics

import torch

from model import build_mlp, count_parameters, layout_name
from train import evaluate, train_run

LAYOUTS = [[30], [15, 15], [10, 10, 10], [6, 6, 6, 6, 6]]
SEEDS = range(10)
PRIMARY_LEARNING_RATE = 0.01
LEARNING_RATES = [0.003, PRIMARY_LEARNING_RATE, 0.03]
TARGETS = [0.80, 0.90, 0.95]


def first_reaching(history, target):
    """Return (epoch, train_seconds) when validation accuracy first hits target."""
    for row in history:
        # Small tolerance: accuracy is a float32 mean.
        if row["val_accuracy"] >= target - 1e-6:
            return row["epoch"], row["train_seconds"]
    return None, None


def median_with_misses(values):
    """Median where a run that never reached the target counts as infinitely slow."""
    median = statistics.median(float("inf") if v is None else v for v in values)
    return None if median == float("inf") else median


def run_experiment(splits):
    """Train everything. Returns (runs, histories, models).

    histories and models are keyed by (learning_rate, layout name, seed).
    """
    # Untimed warm-up so the first measured run does not pay one-off start-up costs.
    train_run(LAYOUTS[0], splits, seed=0, learning_rate=PRIMARY_LEARNING_RATE, epochs=5)

    runs, histories, models = [], {}, {}
    total = len(LEARNING_RATES) * len(SEEDS) * len(LAYOUTS)

    for learning_rate in LEARNING_RATES:
        for seed in SEEDS:
            # Rotate the order so no layout is always timed first.
            shift = seed % len(LAYOUTS)
            for layout in LAYOUTS[shift:] + LAYOUTS[:shift]:
                name = layout_name(layout)
                model, history = train_run(layout, splits, seed, learning_rate)
                _, test_accuracy = evaluate(model, splits.x_test, splits.y_test)

                run = {
                    "learning_rate": learning_rate,
                    "layout": name,
                    "seed": seed,
                    "parameters": count_parameters(model),
                    "final_train_accuracy": history[-1]["train_accuracy"],
                    "final_val_accuracy": history[-1]["val_accuracy"],
                    "best_val_accuracy": max(row["val_accuracy"] for row in history),
                    "final_test_accuracy": test_accuracy,
                    "total_train_seconds": history[-1]["train_seconds"],
                }
                for target in TARGETS:
                    epoch, seconds = first_reaching(history, target)
                    run[f"epochs_to_{round(target * 100)}"] = epoch
                    run[f"seconds_to_{round(target * 100)}"] = seconds

                runs.append(run)
                histories[(learning_rate, name, seed)] = history
                models[(learning_rate, name, seed)] = model

                if len(runs) % 20 == 0:
                    print(f"  {len(runs)}/{total} runs done")

    return runs, histories, models


def summarise(runs):
    """One row per learning rate, layout and target accuracy."""
    summary = []
    for learning_rate in LEARNING_RATES:
        for layout in LAYOUTS:
            name = layout_name(layout)
            group = [
                r for r in runs
                if r["learning_rate"] == learning_rate and r["layout"] == name
            ]
            for target in TARGETS:
                key = round(target * 100)
                epochs = [r[f"epochs_to_{key}"] for r in group]
                reached = [e for e in epochs if e is not None]
                summary.append({
                    "learning_rate": learning_rate,
                    "layout": name,
                    "parameters": group[0]["parameters"],
                    "target_accuracy": target,
                    "runs": len(group),
                    "runs_reached": len(reached),
                    "median_epochs": median_with_misses(epochs),
                    "fastest_epochs": min(reached) if reached else None,
                    "slowest_epochs": max(reached) if len(reached) == len(group) else None,
                    "median_seconds": median_with_misses(
                        [r[f"seconds_to_{key}"] for r in group]
                    ),
                    "median_final_val_accuracy": statistics.median(
                        r["final_val_accuracy"] for r in group
                    ),
                    "median_final_test_accuracy": statistics.median(
                        r["final_test_accuracy"] for r in group
                    ),
                    "median_total_train_seconds": statistics.median(
                        r["total_train_seconds"] for r in group
                    ),
                })
    return summary


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_results(runs, histories, summary, output_dir):
    write_csv(output_dir / "runs.csv", runs)
    write_csv(output_dir / "summary.csv", summary)
    # Per-epoch history is kept for the primary learning rate only.
    write_csv(output_dir / "history.csv", [
        {"layout": name, "seed": seed, **row}
        for (learning_rate, name, seed), history in histories.items()
        if learning_rate == PRIMARY_LEARNING_RATE
        for row in history
    ])


def print_summary(summary):
    print(f"\n{'lr':>6} {'layout':<11} {'params':>6} {'target':>6} "
          f"{'reached':>7} {'epochs':>7} {'seconds':>8} {'test acc':>8}")
    for row in summary:
        epochs = "-" if row["median_epochs"] is None else f"{row['median_epochs']:g}"
        seconds = "-" if row["median_seconds"] is None else f"{row['median_seconds']:.3f}"
        print(f"{row['learning_rate']:>6} {row['layout']:<11} {row['parameters']:>6} "
              f"{row['target_accuracy']:>6.0%} {row['runs_reached']:>4}/{row['runs']:<2} "
              f"{epochs:>7} {seconds:>8} {row['median_final_test_accuracy']:>8.3f}")
