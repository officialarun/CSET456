"""Classification scores shared by Lab 7 and Lab 8."""

import numpy as np

from data import LABELS


def classification_metrics(y_true, y_pred):
    """Per-class precision, recall and F1, plus macro and micro F1."""
    n = len(LABELS)
    confusion = np.zeros((n, n), dtype=np.int64)  # rows: truth, columns: prediction
    np.add.at(confusion, (y_true, y_pred), 1)

    per_class = {}
    for i, label in enumerate(LABELS):
        hit = confusion[i, i]
        predicted, actual = confusion[:, i].sum(), confusion[i, :].sum()
        precision = hit / predicted if predicted else 0.0
        recall = hit / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": float(precision), "recall": float(recall), "f1": float(f1)}

    return {
        "macro_f1": float(np.mean([v["f1"] for v in per_class.values()])),
        # With exactly one label per issue, micro F1 equals accuracy.
        "micro_f1": float(np.trace(confusion) / confusion.sum()),
        "per_class": per_class,
        "confusion": confusion.tolist(),
    }
