# Lab 8 — System Architecture

Lab 8 supplies a different model to [Lab 7's pipeline](../lab7/ARCHITECTURE.md), then compares the two sets of results. Flow as orchestrated by `src/main.py`; `*` marks code imported from `lab7/src/`.

```
 lab7/data/raw/*.csv ──▶ data.py *  ── same 10K / 30K / 100K, validation and test sets
                             │
                             ▼
                      checks.py * + same-split check ──▶ correctness_report.json
                             │           (against lab7/output/split_manifest.json)
                             ▼
 distilbert_model.py ──▶ runner.py *  ◀── engine.py *, metrics.py *
 (tokeniser, model,      3 sizes × 3 seeds
  optimiser)                 │
                             ├──▶ runs/*.json, summary.csv, models/model.pt
                             ▼
                      measure_distilbert.py ◀── measure.py *    (own process)
                             │
                             ├──▶ computation.json
                             ▼
 lab7/output/ ─────────▶ compare.py ──▶ comparison_*.csv, compare_*.png
 (summary.csv,           plots.py * ──▶ validation_curves.png, confusion_matrix.png
  computation.json)
```

## Model

```
subword piece ids (≤ 256)
   → DistilBERT encoder, 6 layers, pretrained
   → output at the [CLS] position
   → linear (768) → ReLU → dropout → linear → 4 class scores      (new, untrained)
```

## Shared interface

Both models map `(input_ids, attention_mask)` to four scores. Because of this, one training loop, one scorer and one cost meter serve both labs, so a difference in results comes from the models and their settings rather than from the code around them.
