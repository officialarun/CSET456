"""Computation cost of the saved DistilBERT. Run after training, in its own process."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR.parent / "lab7" / "src"))

import distilbert_model as bert
from data import load_splits
from measure import measure_saved


def main():
    _, _, test, _ = load_splits()
    measure_saved(bert.DistilBertClassifier(), bert.encode, test.texts, bert.pad_id(),
                  BASE_DIR / "models", BASE_DIR / "output")


if __name__ == "__main__":
    main()
