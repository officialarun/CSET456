"""Three-class 2D spiral dataset: generation, split and standardisation."""

from dataclasses import dataclass

import numpy as np
import torch

NUM_CLASSES = 3
POINTS_PER_CLASS = 500
# Chosen using the [30] baseline only (it reaches 95% validation accuracy on every
# calibration seed), then frozen before the other layouts were trained.
NOISE = 0.4
DATA_SEED = 42
TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15


@dataclass
class Splits:
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    mean: np.ndarray
    std: np.ndarray


def generate_spirals(points_per_class=POINTS_PER_CLASS, noise=NOISE, seed=DATA_SEED):
    """Return (x, y): interleaved spiral arms, one per class.

    The radius grows from 0 to 1 while the angle sweeps 4 radians.
    `noise` is the standard deviation of the jitter added to the angle.
    """
    rng = np.random.default_rng(seed)
    x_parts, y_parts = [], []

    for label in range(NUM_CLASSES):
        radius = np.linspace(0.0, 1.0, points_per_class)
        angle = (
            np.linspace(label * 4.0, (label + 1) * 4.0, points_per_class)
            + rng.normal(0.0, noise, points_per_class)
        )
        x_parts.append(np.column_stack([radius * np.sin(angle), radius * np.cos(angle)]))
        y_parts.append(np.full(points_per_class, label))

    return np.concatenate(x_parts), np.concatenate(y_parts)


def load_splits(points_per_class=POINTS_PER_CLASS, noise=NOISE, seed=DATA_SEED):
    """Stratified train/validation/test split, standardised with train statistics."""
    x, y = generate_spirals(points_per_class, noise, seed)
    rng = np.random.default_rng(seed + 1)

    train_index, val_index, test_index = [], [], []
    for label in range(NUM_CLASSES):
        index = rng.permutation(np.flatnonzero(y == label))
        n_train = round(len(index) * TRAIN_FRACTION)
        n_val = round(len(index) * VALIDATION_FRACTION)
        train_index.extend(index[:n_train])
        val_index.extend(index[n_train:n_train + n_val])
        test_index.extend(index[n_train + n_val:])

    mean = x[train_index].mean(axis=0)
    std = x[train_index].std(axis=0)

    def tensors(index):
        features = (x[index] - mean) / std
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(y[index], dtype=torch.long),
        )

    return Splits(*tensors(train_index), *tensors(val_index), *tensors(test_index), mean, std)
