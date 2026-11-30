"""Run training sizes x seeds for one model and collect the results.

Each finished run is saved immediately and skipped on a rerun, so a long job can
be resumed. Delete output/runs/ to start again from scratch.
"""

import csv
import gc
import json
import random
import statistics

import numpy as np
import torch

from checks import check_beats_majority, require_passed
from data import LABELS, TRAIN_SIZES, train_subset
from engine import fit, predict
from measure import measure
from metrics import classification_metrics

SEEDS = [0, 1, 2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_all(build, train, validation, test, report, output_dir, model_dir):
    """`build(seed, train_examples)` returns a dict with the model and its settings:
    model, encode, pad_id, optimizer, batch_size, max_epochs, patience, make_scheduler.
    """
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    for seed in SEEDS:
        for size in TRAIN_SIZES:
            path = runs_dir / f"size{size}_seed{seed}.json"
            if path.exists():
                print(f"  size {size:>6}  seed {seed}: already done")
                continue

            print(f"  size {size:>6}  seed {seed}", flush=True)
            set_seed(seed)
            subset = train_subset(train, size, report)
            setup = build(seed, subset)
            model, encode, pad_id = setup["model"], setup["encode"], setup["pad_id"]

            result = fit(
                model,
                (encode(subset.texts), subset.labels),
                (encode(validation.texts), validation.labels),
                pad_id, setup["optimizer"], setup["batch_size"], setup["max_epochs"],
                setup["patience"], seed, setup.get("make_scheduler"),
            )
            predictions = predict(model, encode(test.texts), pad_id)
            result["test"] = classification_metrics(test.labels, predictions)
            result.update({"train_size": size, "seed": seed})
            print(f"    test macro-F1 {result['test']['macro_f1']:.4f}  "
                  f"micro-F1 {result['test']['micro_f1']:.4f}", flush=True)
            result["majority_check"] = check_beats_majority(result["test"]["micro_f1"], test.labels)

            if size == max(TRAIN_SIZES) and seed == SEEDS[0]:
                torch.save(model.state_dict(), model_dir / "model.pt")
                cost = measure(model, encode, test.texts, pad_id)
                (output_dir / "computation.json").write_text(json.dumps(cost, indent=2))

            path.write_text(json.dumps(result, indent=2))
            # Checked after saving, so a failure never discards a finished run.
            require_passed([result["majority_check"]])
            del model, setup
            free_gpu()

    return load_runs(output_dir)


def load_runs(output_dir):
    runs = [json.loads(p.read_text()) for p in (output_dir / "runs").glob("*.json")]
    return sorted(runs, key=lambda r: (r["train_size"], r["seed"]))


def summarise(runs, output_dir):
    """Mean and standard deviation over seeds for each training size."""
    rows = []
    for size in sorted({r["train_size"] for r in runs}):
        group = [r for r in runs if r["train_size"] == size]

        def stats(values):
            return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0

        row = {"train_size": size, "seeds": len(group)}
        for key in ("macro_f1", "micro_f1"):
            row[f"{key}_mean"], row[f"{key}_std"] = stats([r["test"][key] for r in group])
        for label in LABELS:
            row[f"f1_{label}"] = statistics.mean(r["test"]["per_class"][label]["f1"] for r in group)
        for key in ("best_epoch", "seconds_to_best_epoch", "train_seconds",
                    "examples_per_second", "peak_gpu_mb"):
            row[key] = statistics.mean(r[key] for r in group)
        row["epochs_run"] = statistics.mean(len(r["history"]) for r in group)
        rows.append(row)

    with open(output_dir / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'train':>7} {'macro-F1':>16} {'micro-F1':>16} {'train s':>8} {'GPU MB':>7}")
    for r in rows:
        print(f"{r['train_size']:>7} {r['macro_f1_mean']:>8.4f} ±{r['macro_f1_std']:.4f}"
              f" {r['micro_f1_mean']:>8.4f} ±{r['micro_f1_std']:.4f}"
              f" {r['train_seconds']:>8.0f} {r['peak_gpu_mb']:>7.0f}")
    return rows
