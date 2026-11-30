"""Computation cost of the saved LSTM. Run after training, in its own process."""

from pathlib import Path

import lstm_model as lstm
from data import TRAIN_SIZES, load_splits, train_subset
from measure import measure_saved

BASE_DIR = Path(__file__).resolve().parent.parent


def main():
    train, _, test, report = load_splits()
    # The same vocabulary the saved model was trained with.
    vocabulary = lstm.Vocabulary(train_subset(train, max(TRAIN_SIZES), report).texts)
    measure_saved(lstm.LSTMClassifier(len(vocabulary)), vocabulary.encode, test.texts,
                  lstm.PAD_ID, BASE_DIR / "models", BASE_DIR / "output")


if __name__ == "__main__":
    main()
