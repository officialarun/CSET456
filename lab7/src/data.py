"""Load the raw issue CSVs and build fixed splits.

Both Lab 7 and Lab 8 use this module, so they train and test on identical issues.
The training file is large, so it is read twice and never held in memory.
"""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
LABELS = ["bug", "feature", "question", "documentation"]
# Class shares of the full training set, from the NLBSE'23 page.
PUBLISHED_TRAIN_SHARES = {"bug": 0.526, "feature": 0.370, "question": 0.060, "documentation": 0.044}
SHARE_TOLERANCE = 0.01
PUBLISHED_TRAIN_ROWS = 1_275_881
TRAIN_SIZES = [10_000, 30_000, 100_000]  # nested: each contains the smaller ones
VALIDATION_SIZE = 10_000
SPLIT_SEED = 42
BODY_CHARS = 4000  # far more than 256 tokens; keeps tokenisation fast


@dataclass
class Examples:
    ids: list
    texts: list
    labels: np.ndarray

    def __len__(self):
        return len(self.ids)

    def subset(self, index):
        return Examples([self.ids[i] for i in index], [self.texts[i] for i in index],
                        self.labels[index])


def iter_rows(name):
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python lab7/src/download_data.py")
    with open(path, encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def text_of(row):
    return f"{row['title'].strip()}\n{row['body'].strip()[:BODY_CHARS]}"


def to_examples(rows):
    return Examples(
        [row["id"] for row in rows],
        [text_of(row) for row in rows],
        np.array([LABELS.index(row["labels"]) for row in rows], dtype=np.int64),
    )


def fingerprint(text):
    return hashlib.md5(text.encode("utf-8")).digest()


def scan_training_file(test_ids, test_texts):
    """First pass: which training rows may be used?

    An issue is dropped if its id or its text is in the test set, or if it
    repeats an earlier training row. Returns the usable row numbers, their
    labels and a report.
    """
    seen_ids, seen_texts = set(), set()
    positions, labels = [], []
    counts = dict.fromkeys(LABELS, 0)
    in_test = repeated = total = 0

    for position, row in enumerate(iter_rows("train")):
        total += 1
        counts[row["labels"]] += 1
        key, text = row["id"], fingerprint(text_of(row))
        if key in test_ids or text in test_texts:
            in_test += 1
        elif key in seen_ids or text in seen_texts:
            repeated += 1
        else:
            seen_ids.add(key)
            seen_texts.add(text)
            positions.append(position)
            labels.append(row["labels"])

    shares = {label: counts[label] / total for label in LABELS}
    matches = total == PUBLISHED_TRAIN_ROWS and all(
        abs(shares[k] - PUBLISHED_TRAIN_SHARES[k]) <= SHARE_TOLERANCE for k in LABELS)
    if not matches:
        raise RuntimeError(f"Training file does not match its description: {total} rows, {shares}")

    return positions, np.array(labels), {
        "train_rows_read": total,
        "class_shares": shares,
        "published_shares": PUBLISHED_TRAIN_SHARES,
        "removed_because_in_test": in_test,
        "removed_as_repeat": repeated,
    }


def load_splits():
    """Return (train, validation, test, report).

    `train` holds the largest training set, ordered so that its first
    `train_subset(train, n)` examples are a stratified sample of size n.
    """
    test = to_examples(list(iter_rows("test")))
    positions, pool_labels, report = scan_training_file(
        set(test.ids), {fingerprint(text) for text in test.texts})

    rng = np.random.default_rng(SPLIT_SEED)
    by_class = {k: rng.permutation(np.flatnonzero(pool_labels == k)) for k in LABELS}
    shares = {k: len(index) / len(pool_labels) for k, index in by_class.items()}

    def take(label, size):
        return round(size * shares[label])

    validation_index = np.concatenate(
        [by_class[k][:take(k, VALIDATION_SIZE)] for k in LABELS])

    # Build the largest training set in nested blocks.
    train_index, used = [], {k: take(k, VALIDATION_SIZE) for k in LABELS}
    previous = {k: 0 for k in LABELS}
    block_sizes = []
    for size in TRAIN_SIZES:
        block = np.concatenate([
            by_class[k][used[k]:used[k] + take(k, size) - previous[k]] for k in LABELS])
        for k in LABELS:
            used[k] += take(k, size) - previous[k]
            previous[k] = take(k, size)
        train_index.extend(rng.permutation(block))
        block_sizes.append(len(train_index))

    # Second pass: fetch only the chosen rows.
    wanted = {positions[i] for i in train_index} | {positions[i] for i in validation_index}
    chosen = {p: row for p, row in enumerate(iter_rows("train")) if p in wanted}
    train = to_examples([chosen[positions[i]] for i in train_index])
    validation = to_examples([chosen[positions[i]] for i in validation_index])

    report.update({
        "train_sizes": dict(zip(map(str, TRAIN_SIZES), block_sizes)),
        "validation_size": len(validation),
        "test_size": len(test),
        "test_class_counts": {k: int((test.labels == i).sum()) for i, k in enumerate(LABELS)},
    })
    return train, validation, test, report


def train_subset(train, size, report):
    return train.subset(np.arange(report["train_sizes"][str(size)]))


def save_split_report(train, validation, report, output_dir):
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2))
    (output_dir / "split_manifest.json").write_text(json.dumps(
        {"train_ids": train.ids, "validation_ids": validation.ids}))
