"""Computation cost of a trained model: size and inference speed.

Inference is timed end to end (text to prediction, so tokenisation counts), in
full precision, for both models.
"""

import copy
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from engine import DEVICE, collate, synchronize

THROUGHPUT_ISSUES = 4096
THROUGHPUT_BATCH = 64
LATENCY_ISSUES = 200
CPU_THREADS = 4


def size_on_disk_mb(model):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.pt"
        torch.save(model.state_dict(), path)
        return path.stat().st_size / 1024**2


@torch.no_grad()
def latency_ms(model, encode, texts, pad_id, device):
    """Median time to classify one issue at a time."""
    times = []
    for position, text in enumerate([texts[0]] * 5 + texts):
        started = time.perf_counter()
        sequences = encode([text])
        input_ids, mask = collate(sequences, [0], pad_id, device)
        model(input_ids, mask).argmax(dim=1).item()
        if position >= 5:  # the first calls are warm-up
            times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times)


@torch.no_grad()
def measure(model, encode, texts, pad_id):
    """`encode` turns a list of strings into a list of token-id lists."""
    model.eval()
    index = np.random.default_rng(0).choice(len(texts), THROUGHPUT_ISSUES, replace=False)
    sample = [texts[i] for i in index]
    results = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "size_on_disk_mb": size_on_disk_mb(model),
    }

    def run_batches():
        for start in range(0, len(sample), THROUGHPUT_BATCH):
            sequences = encode(sample[start:start + THROUGHPUT_BATCH])
            input_ids, mask = collate(sequences, range(len(sequences)), pad_id)
            model(input_ids, mask).argmax(dim=1).cpu()

    run_batches()  # warm-up
    synchronize()
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    run_batches()
    synchronize()
    results["gpu_issues_per_second"] = len(sample) / (time.perf_counter() - started)
    if DEVICE.type == "cuda":
        results["inference_peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 1024**2

    results["gpu_latency_ms"] = latency_ms(model, encode, sample[:LATENCY_ISSUES], pad_id, DEVICE)

    threads = torch.get_num_threads()
    torch.set_num_threads(CPU_THREADS)
    cpu_model = copy.deepcopy(model).to("cpu")
    results["cpu_latency_ms"] = latency_ms(
        cpu_model, encode, sample[:LATENCY_ISSUES], pad_id, torch.device("cpu"))
    results["cpu_threads"] = CPU_THREADS
    torch.set_num_threads(threads)
    return results
