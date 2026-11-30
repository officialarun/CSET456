import json
import subprocess
import sys
import time
from pathlib import Path

import torch

import lstm_model as lstm
from checks import check_initial_loss, check_overfit, check_split, require_passed
from data import load_splits, save_split_report
from engine import DEVICE
from runner import run_all, set_seed, summarise

BASE_DIR = Path(__file__).resolve().parent.parent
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
    script = Path(__file__).resolve().parent / "measure_lstm.py"
    subprocess.run([sys.executable, str(script)], check=True)


def build(seed, train):
    vocabulary = lstm.Vocabulary(train.texts)
    model = lstm.LSTMClassifier(len(vocabulary)).to(DEVICE)
    return {
        "model": model,
        "encode": vocabulary.encode,
        "pad_id": lstm.PAD_ID,
        "optimizer": torch.optim.Adam(model.parameters(), lr=lstm.LEARNING_RATE),
        "batch_size": lstm.BATCH_SIZE,
        "max_epochs": lstm.MAX_EPOCHS,
        "patience": lstm.PATIENCE,
    }


def run_checks(train, validation, test):
    sample = train.subset(range(2000))
    set_seed(0)
    setup = build(0, sample)
    sequences = setup["encode"](sample.texts)
    results = [
        check_split(train, validation, test),
        check_initial_loss(setup["model"], sequences, sample.labels, lstm.PAD_ID),
        check_overfit(setup["model"], sequences, sample.labels, lstm.PAD_ID, setup["optimizer"],
                      setup["batch_size"]),
    ]
    (OUTPUT_DIR / "correctness_report.json").write_text(json.dumps(results, indent=2))
    require_passed(results)


def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("=" * 78)
    print("                    SPECIAL TOPICS IN DEVOPS - LAB 7")
    print("               GITHUB ISSUE CLASSIFICATION WITH AN LSTM")
    print("=" * 78)
    print(f"Device: {torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'CPU'}")

    print_step("STEP 1 — DATA")
    train, validation, test, report = load_splits()
    save_split_report(train, validation, report, OUTPUT_DIR)
    print(json.dumps(report, indent=2))

    print_step("STEP 2 — CORRECTNESS CHECKS")
    run_checks(train, validation, test)

    print_step("STEP 3 — TRAINING")
    runs = run_all(build, train, validation, test, report, OUTPUT_DIR, MODEL_DIR)

    print_step("STEP 4 — SUMMARY (mean ± std over seeds)")
    summarise(runs, OUTPUT_DIR)

    print_step("STEP 5 — COMPUTATION COST")
    measure_cost()

    print_step("STEP 6 — PLOTS")
    from plots import plot_confusion, plot_validation_curves
    plot_validation_curves(runs, "LSTM: learning curves", OUTPUT_DIR / "validation_curves.png")
    plot_confusion(runs, "LSTM: test confusion matrix", OUTPUT_DIR / "confusion_matrix.png")
    print(f"  written to {OUTPUT_DIR}")

    print(f"\nExecution time: {time.time() - start_time:.0f} seconds")


if __name__ == "__main__":
    main()
