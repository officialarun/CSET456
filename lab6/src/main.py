import time
from pathlib import Path

import torch

from correctness import run_correctness_checks
from data import load_splits
from experiment import LAYOUTS, print_summary, run_experiment, save_results, summarise
from model import build_mlp, count_parameters, layout_name

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"


def print_header():

    print("\n")
    print("=" * 78)
    print("                    SPECIAL TOPICS IN DEVOPS")
    print("                             LAB - 6")
    print("            SAME 30 HIDDEN NODES, DIFFERENT NETWORK DEPTHS")
    print("=" * 78)


def print_step(title):

    print("\n")
    print("#" * 78)
    print(f"# {title}")
    print("#" * 78)


def main():

    start_time = time.time()

    # One thread: the network is tiny and this keeps timings comparable.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    print_header()

    print_step("STEP 1 — DATA")
    splits = load_splits()
    print(f"  train={len(splits.x_train)}  validation={len(splits.x_val)}  "
          f"test={len(splits.x_test)}")

    print_step("STEP 2 — LAYOUTS")
    for layout in LAYOUTS:
        print(f"  {layout_name(layout):<11} hidden nodes={sum(layout)}  "
              f"parameters={count_parameters(build_mlp(layout))}")

    print_step("STEP 3 — CORRECTNESS CHECKS")
    run_correctness_checks(LAYOUTS, splits, OUTPUT_DIR)

    print_step("STEP 4 — TRAINING (takes a few minutes)")
    runs, histories, models = run_experiment(splits)

    print_step("STEP 5 — SUMMARY (medians over 10 seeds)")
    summary = summarise(runs)
    save_results(runs, histories, summary, OUTPUT_DIR)
    print_summary(summary)

    print_step("STEP 6 — PLOTS")
    # Imported here so the training steps do not depend on matplotlib.
    from plots import make_plots
    make_plots(runs, histories, models, splits, OUTPUT_DIR)
    print(f"  written to {OUTPUT_DIR}")

    print(f"\nExecution time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
