"""Correctness checks run before the experiments, for either model."""

import math

import numpy as np
import torch
from torch import nn

from data import LABELS
from engine import DEVICE, collate

INITIAL_LOSS_TOLERANCE = 0.15
OVERFIT_MAX_STEPS = 300


def check_split(train, validation, test):
    """No issue may be in more than one split."""
    train_text, val_text, test_text = set(train.texts), set(validation.texts), set(test.texts)
    overlap = {
        "train_validation": len(set(train.ids) & set(validation.ids)) + len(train_text & val_text),
        "train_test": len(set(train.ids) & set(test.ids)) + len(train_text & test_text),
        "validation_test": len(set(validation.ids) & set(test.ids)) + len(val_text & test_text),
    }
    return {"check": "no_overlap_between_splits", "passed": not any(overlap.values()), **overlap}


def check_initial_loss(model, sequences, labels, pad_id):
    """Before training, four classes should be near equally likely: loss close to ln 4."""
    index = np.random.default_rng(0).choice(len(sequences), 512, replace=False)
    model.eval()
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(index), 64):
            part = index[start:start + 64]
            logits = model(*collate(sequences, part, pad_id))
            target = torch.from_numpy(labels[part]).to(DEVICE)
            total += nn.functional.cross_entropy(logits, target, reduction="sum").item()
    loss = total / len(index)
    return {"check": "initial_loss", "passed": abs(loss - math.log(len(LABELS))) < INITIAL_LOSS_TOLERANCE,
            "loss": loss, "ln_classes": math.log(len(LABELS))}


def check_overfit(model, sequences, labels, pad_id, optimizer, batch_size):
    """The model and loss must be able to memorise one training batch."""
    index = np.arange(batch_size)
    input_ids, mask = collate(sequences, index, pad_id)
    target = torch.from_numpy(labels[index]).to(DEVICE)
    accuracy, step = 0.0, 0
    for step in range(1, OVERFIT_MAX_STEPS + 1):
        model.train()
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(input_ids, mask), target).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            accuracy = (model(input_ids, mask).argmax(dim=1) == target).float().mean().item()
        if accuracy == 1.0:
            break
    return {"check": "overfit_small_batch", "passed": accuracy == 1.0,
            "examples": len(index), "accuracy": accuracy, "steps": step}


def check_beats_majority(micro_f1, test_labels):
    """A trained model must do better than always answering the commonest class."""
    majority = float(np.bincount(test_labels).max() / len(test_labels))
    return {"check": "beats_majority_class", "passed": micro_f1 > majority + 0.05,
            "model_micro_f1": micro_f1, "majority_micro_f1": majority}


def require_passed(results):
    for result in results:
        print(f"  [{'PASS' if result['passed'] else 'FAIL'}] {result['check']}")
    failed = [r for r in results if not r["passed"]]
    if failed:
        raise RuntimeError(f"Correctness checks failed: {failed}")
