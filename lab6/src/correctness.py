"""Checks that the networks and training loop behave as they should."""

import json
import math

import torch
from torch import nn

from data import NUM_CLASSES
from model import INPUT_DIM, build_mlp, count_parameters, expected_parameters, layout_name
from train import evaluate, train_run

TOTAL_HIDDEN_NODES = 30
INITIAL_LOSS_TOLERANCE = 0.1
OVERFIT_POINTS_PER_CLASS = 10
OVERFIT_MAX_STEPS = 2000
BASELINE_MARGIN = 0.25
BASELINE_EPOCHS = 200


def check_structure(layout, splits):
    torch.manual_seed(0)
    model = build_mlp(layout)
    output_shape = list(model(splits.x_train).shape)
    parameters = count_parameters(model)
    passed = (
        sum(layout) == TOTAL_HIDDEN_NODES
        and parameters == expected_parameters(layout)
        and output_shape == [len(splits.x_train), NUM_CLASSES]
    )
    return passed, {
        "hidden_nodes": sum(layout),
        "parameters": parameters,
        "expected_parameters": expected_parameters(layout),
        "output_shape": output_shape,
    }


def check_initial_loss(layout, splits):
    """An untrained classifier should be near chance level: loss close to ln(3)."""
    torch.manual_seed(0)
    loss, _ = evaluate(build_mlp(layout), splits.x_train, splits.y_train)
    passed = abs(loss - math.log(NUM_CLASSES)) < INITIAL_LOSS_TOLERANCE
    return passed, {"initial_loss": loss, "ln_classes": math.log(NUM_CLASSES)}


def check_gradients(layout):
    """Compare autograd with finite differences for every weight and bias."""
    torch.manual_seed(0)
    model = build_mlp(layout).double()
    x = torch.randn(8, INPUT_DIM, dtype=torch.float64)
    y = torch.randint(0, NUM_CLASSES, (8,))
    names = [name for name, _ in model.named_parameters()]
    values = tuple(p.detach().clone().requires_grad_(True) for p in model.parameters())

    def loss_of(*parameters):
        logits = torch.func.functional_call(model, dict(zip(names, parameters)), (x,))
        return nn.functional.cross_entropy(logits, y)

    passed = torch.autograd.gradcheck(loss_of, values, raise_exception=False)
    return passed, {"tensors_checked": len(values)}


def check_overfit(layout, splits):
    """A correct model and loop must be able to memorise a handful of points."""
    index = torch.cat([
        torch.nonzero(splits.y_train == label).flatten()[::35][:OVERFIT_POINTS_PER_CLASS]
        for label in range(NUM_CLASSES)
    ])
    x, y = splits.x_train[index], splits.y_train[index]

    torch.manual_seed(0)
    model = build_mlp(layout)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    steps, accuracy = 0, 0.0
    for steps in range(1, OVERFIT_MAX_STEPS + 1):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
        _, accuracy = evaluate(model, x, y)
        if accuracy == 1.0:
            break

    return accuracy == 1.0, {"points": len(x), "accuracy": accuracy, "steps": steps}


def check_beats_linear(layout, splits):
    """The hidden layer must be doing real work on a non-linear problem."""
    results = {}
    for name, hidden in (("linear", []), (layout_name(layout), layout)):
        model, _ = train_run(hidden, splits, seed=0, learning_rate=0.01, epochs=BASELINE_EPOCHS)
        _, results[name] = evaluate(model, splits.x_test, splits.y_test)

    gain = results[layout_name(layout)] - results["linear"]
    return gain > BASELINE_MARGIN, {"test_accuracy": results, "gain": gain}


def check_reproducible(layout, splits):
    runs = [
        [row["train_loss"] for row in train_run(layout, splits, 0, 0.01, epochs=5)[1]]
        for _ in range(2)
    ]
    return runs[0] == runs[1], {"losses": runs[0]}


def run_correctness_checks(layouts, splits, output_dir):
    """Run every check, save a report, and stop the pipeline on any failure."""
    report = []

    def record(check, layout, result):
        passed, details = result
        report.append({"check": check, "layout": layout_name(layout), "passed": passed, **details})
        print(f"  [{'PASS' if passed else 'FAIL'}] {check:<20} {layout_name(layout)}")

    for layout in layouts:
        record("structure", layout, check_structure(layout, splits))
        record("initial_loss", layout, check_initial_loss(layout, splits))
        record("gradient_check", layout, check_gradients(layout))
        record("overfit_small_batch", layout, check_overfit(layout, splits))
        record("reproducibility", layout, check_reproducible(layout, splits))
    record("beats_linear_model", layouts[0], check_beats_linear(layouts[0], splits))

    path = output_dir / "correctness_report.json"
    path.write_text(json.dumps(report, indent=2))

    failed = [f"{r['check']} ({r['layout']})" for r in report if not r["passed"]]
    if failed:
        raise RuntimeError(f"Correctness checks failed: {', '.join(failed)}. See {path}")
