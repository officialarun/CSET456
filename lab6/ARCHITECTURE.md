# Lab 6 — System Architecture

Data flow from the generated spiral dataset to the depth comparison, as orchestrated by `src/main.py`.

```
                 ┌──────────────────────────────────┐
                 │             data.py              │
                 │ 3-class spirals → split → scale  │
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │             model.py             │
                 │ [30] [15,15] [10,10,10] [6 × 5]  │
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │          correctness.py          │──▶ correctness_report.json
                 │   stops the run if a check fails │
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐        ┌──────────────┐
                 │          experiment.py           │◀──────▶│   train.py   │
                 │ 4 layouts × 10 seeds × 3 rates   │        │ one run +    │
                 └──────────────────────────────────┘        │ history      │
                                  │                          └──────────────┘
                                  ├──▶ runs.csv, summary.csv, history.csv
                                  ▼
                 ┌──────────────────────────────────┐
                 │             plots.py             │──▶ *.png
                 └──────────────────────────────────┘
```

## Network shapes

Input (2 features) → hidden layers with tanh → output (3 logits).

```
30          : 2 → 30 → 3
15-15       : 2 → 15 → 15 → 3
10-10-10    : 2 → 10 → 10 → 10 → 3
6-6-6-6-6   : 2 → 6 → 6 → 6 → 6 → 6 → 3
```

## Notes

- `correctness.py` also calls `train.py` (for the linear-baseline and reproducibility checks).
- Training and evaluation are separate in `train.py`, so the recorded seconds exclude evaluation.
- All paths resolve from the script location, so output always lands in `lab6/output/`.
