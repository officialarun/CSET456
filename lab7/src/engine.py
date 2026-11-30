"""Batching, training and prediction shared by the LSTM and the transformer.

Every model takes (input_ids, attention_mask) and returns logits, so both labs
are trained and timed by exactly the same code.
"""

import copy
import time

import numpy as np
import torch
from torch import nn

from metrics import classification_metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_batches(lengths, batch_size, rng=None):
    """Group similar lengths together to avoid wasted padding.

    With `rng` the data is shuffled first (training); without it, sorted (evaluation).
    """
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]

    order = rng.permutation(len(lengths))
    batches = []
    chunk = batch_size * 50
    for start in range(0, len(order), chunk):
        part = order[start:start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches.extend(part[i:i + batch_size] for i in range(0, len(part), batch_size))
    rng.shuffle(batches)
    return batches


def collate(sequences, index, pad_id, device=DEVICE):
    width = max(len(sequences[i]) for i in index)
    input_ids = torch.full((len(index), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(index), width), dtype=torch.long)
    for row, i in enumerate(index):
        length = len(sequences[i])
        input_ids[row, :length] = torch.tensor(sequences[i], dtype=torch.long)
        mask[row, :length] = 1
    return input_ids.to(device), mask.to(device)


def autocast(enabled):
    return torch.autocast("cuda", dtype=torch.float16, enabled=enabled and DEVICE.type == "cuda")


def synchronize():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def predict(model, sequences, pad_id, batch_size=128, amp=True):
    """Predicted class per sequence, in the original order."""
    model.eval()
    lengths = np.array([len(s) for s in sequences])
    predictions = np.empty(len(sequences), dtype=np.int64)
    for index in make_batches(lengths, batch_size):
        input_ids, mask = collate(sequences, index, pad_id)
        with autocast(amp):
            logits = model(input_ids, mask)
        predictions[index] = logits.argmax(dim=1).cpu().numpy()
    return predictions


def fit(model, train, validation, pad_id, optimizer, batch_size, max_epochs, patience, seed,
        make_scheduler=None, log=print):
    """Train with early stopping on validation macro F1; restore the best epoch.

    `train` and `validation` are (sequences, labels) pairs. Training time covers
    the training batches only, not validation.
    """
    sequences, labels = train
    lengths = np.array([len(s) for s in sequences])
    rng = np.random.default_rng(seed)
    steps_per_epoch = (len(sequences) + batch_size - 1) // batch_size
    scheduler = make_scheduler(optimizer, steps_per_epoch * max_epochs) if make_scheduler else None
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    loss_function = nn.CrossEntropyLoss()

    history, best, best_state = [], None, None
    train_seconds, peak_bytes = 0.0, 0

    for epoch in range(1, max_epochs + 1):
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        synchronize()
        started = time.perf_counter()
        total_loss = torch.zeros((), device=DEVICE)

        for index in make_batches(lengths, batch_size, rng):
            input_ids, mask = collate(sequences, index, pad_id)
            target = torch.from_numpy(labels[index]).to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with autocast(True):
                loss = loss_function(model(input_ids, mask), target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # A lower scale means the optimizer step was skipped.
            if scheduler and scaler.get_scale() >= scale_before:
                scheduler.step()
            total_loss += loss.detach() * len(index)

        synchronize()
        epoch_seconds = time.perf_counter() - started
        train_seconds += epoch_seconds
        if DEVICE.type == "cuda":
            peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated())

        val = classification_metrics(validation[1], predict(model, validation[0], pad_id))
        row = {
            "epoch": epoch,
            "train_loss": float(total_loss.item() / len(sequences)),
            "val_macro_f1": val["macro_f1"],
            "val_micro_f1": val["micro_f1"],
            "epoch_seconds": epoch_seconds,
            "cumulative_seconds": train_seconds,
        }
        history.append(row)
        log(f"    epoch {epoch}: loss {row['train_loss']:.3f}  "
            f"val macro-F1 {row['val_macro_f1']:.4f}  ({epoch_seconds:.0f}s)")

        if best is None or val["macro_f1"] > best["val_macro_f1"]:
            best, best_state = row, copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()})
        elif epoch - best["epoch"] >= patience:
            break

    model.load_state_dict(best_state)
    return {
        "history": history,
        "best_epoch": best["epoch"],
        "seconds_to_best_epoch": best["cumulative_seconds"],
        "train_seconds": train_seconds,
        "examples_per_second": len(sequences) * len(history) / train_seconds,
        "peak_gpu_mb": peak_bytes / 1024**2,
    }
