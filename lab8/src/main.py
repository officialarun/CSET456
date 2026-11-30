import json
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LAB7_DIR = BASE_DIR.parent / "lab7"
# Lab 8 reuses Lab 7's data, training, scoring and measurement code unchanged.
sys.path.append(str(LAB7_DIR / "src"))

import torch

import distilbert_model as bert
from checks import check_initial_loss, check_overfit, require_passed
from data import load_splits
from engine import DEVICE
from runner import run_all, set_seed, summarise

OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"


def print_step(title):
    print("\n" + "#" * 78)
    print(f"# {title}")
    print("#" * 78)


def measure_cost():
    """In a separate process, so that nothing left over from training is counted."""
    if not (MODEL_DIR / "model.pt").exists():
        print("  no saved model (models/ is not in git): keeping output/computation.json")
        return
    script = Path(__file__).resolve().parent / "measure_distilbert.py"
    subprocess.run([sys.executable, str(script)], check=True)


def build(seed, train):
    model = bert.DistilBertClassifier().to(DEVICE)
    return {
        "model": model,
        "encode": bert.encode,
        "pad_id": bert.pad_id(),
        "optimizer": bert.make_optimizer(model),
        "batch_size": bert.BATCH_SIZE,
        "max_epochs": bert.MAX_EPOCHS,
        "patience": bert.PATIENCE,
        "make_scheduler": bert.make_scheduler,
    }


def check_same_split(train, validation):
    """The comparison is only fair if both labs used identical issues."""
    manifest = json.loads((LAB7_DIR / "output" / "split_manifest.json").read_text())
    same = manifest == {"train_ids": train.ids, "validation_ids": validation.ids}
    return {"check": "same_split_as_lab7", "passed": same}


def run_checks(train, validation):
    sample = train.subset(range(2000))
    set_seed(0)
    setup = build(0, sample)
    sequences = setup["encode"](sample.texts)
    results = [
        check_same_split(train, validation),
        check_initial_loss(setup["model"], sequences, sample.labels, setup["pad_id"]),
        check_overfit(setup["model"], sequences, sample.labels, setup["pad_id"],
                      setup["optimizer"], setup["batch_size"]),
    ]
    (OUTPUT_DIR / "correctness_report.json").write_text(json.dumps(results, indent=2))
    require_passed(results)


def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 78)
    print("                    SPECIAL TOPICS IN DEVOPS - LAB 8")
    print("          GITHUB ISSUE CLASSIFICATION WITH DISTILBERT, VS LSTM")
    print("=" * 78)
    print(f"Device: {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}")

    print_step("STEP 1 — DATA (same splits as Lab 7)")
    train, validation, test, report = load_splits()
    print(f"  train={len(train)}  validation={len(validation)}  test={len(test)}")

    print_step("STEP 2 — CORRECTNESS CHECKS")
    run_checks(train, validation)

    print_step("STEP 3 — FINE-TUNING")
    runs = run_all(build, train, validation, test, report, OUTPUT_DIR, MODEL_DIR)

    print_step("STEP 4 — SUMMARY (mean ± std over seeds)")
    summarise(runs, OUTPUT_DIR)

    print_step("STEP 5 — COMPUTATION COST")
    measure_cost()

    print_step("STEP 6 — COMPARISON WITH LAB 7")
    from compare import compare
    from plots import plot_confusion, plot_validation_curves
    plot_validation_curves(runs, "DistilBERT: learning curves", OUTPUT_DIR / "validation_curves.png")
    plot_confusion(runs, "DistilBERT: test confusion matrix", OUTPUT_DIR / "confusion_matrix.png")
    compare(LAB7_DIR / "output", OUTPUT_DIR)

    print(f"\nExecution time: {time.time() - start_time:.0f} seconds")


if __name__ == "__main__":
    main()
