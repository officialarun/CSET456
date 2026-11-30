"""One training run with per-epoch history."""

import time

import torch
from torch import nn

from model import build_mlp

BATCH_SIZE = 64
EPOCHS = 500


@torch.no_grad()
def evaluate(model, x, y):
    """Return (mean cross-entropy loss, accuracy)."""
    logits = model(x)
    loss = nn.functional.cross_entropy(logits, y).item()
    accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def train_run(hidden_layers, splits, seed, learning_rate, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """Train with Adam and return (model, history).

    `train_seconds` is cumulative time spent in the training loop only;
    the per-epoch evaluation is not counted.
    """
    torch.manual_seed(seed)
    model = build_mlp(hidden_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    # Separate generator: every layout sees the same batch order for a given seed.
    shuffle = torch.Generator().manual_seed(seed)

    history = []
    train_seconds = 0.0
    n_train = len(splits.x_train)

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        order = torch.randperm(n_train, generator=shuffle)
        for start in range(0, n_train, batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_function(model(splits.x_train[batch]), splits.y_train[batch])
            loss.backward()
            optimizer.step()
        train_seconds += time.perf_counter() - started

        train_loss, train_accuracy = evaluate(model, splits.x_train, splits.y_train)
        val_loss, val_accuracy = evaluate(model, splits.x_val, splits.y_val)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "train_seconds": train_seconds,
        })

    return model, history
