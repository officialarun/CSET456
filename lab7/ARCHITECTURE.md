# Lab 7 — System Architecture

Data flow from the raw issue reports to the LSTM results, as orchestrated by `src/main.py`.

```
 download_data.py ──▶ data/raw/train.csv, test.csv        (not committed)
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │             data.py *            │──▶ split_report.json
                 │ remove leaks → 10K / 30K / 100K  │    split_manifest.json
                 │ nested sets, 10K val, 142K test  │
                 └──────────────────────────────────┘
                                  │
                                  ▼
                 ┌──────────────────────────────────┐
                 │           checks.py *            │──▶ correctness_report.json
                 └──────────────────────────────────┘
                                  │
                                  ▼
   lstm_model.py ──▶ ┌──────────────────────────────────┐ ◀── engine.py *  (train, predict)
  (vocabulary and    │           runner.py *            │ ◀── metrics.py * (F1)
   BiLSTM)           │     3 sizes × 3 seeds            │
                     └──────────────────────────────────┘
                                  │
                                  ├──▶ runs/*.json, summary.csv, models/model.pt
                                  ▼
                 ┌──────────────────────────────────┐
                 │  measure_lstm.py, own process    │ ◀── measure.py * (size, speed, memory)
                 └──────────────────────────────────┘
                                  │
                                  ├──▶ computation.json
                                  ▼
                 ┌──────────────────────────────────┐
                 │             plots.py             │──▶ *.png
                 └──────────────────────────────────┘
```

`*` = also used unchanged by Lab 8, so both models see the same data and are scored and timed by the same code.

## Model

```
token ids (≤ 256)
   → embedding (128)
   → 2-layer bidirectional LSTM (256 per direction)
   → [mean over time ‖ max over time]  (1024)
   → linear → 4 class scores
```

## The one interface both labs share

A model is anything that maps `(input_ids, attention_mask)` to four scores. Each lab supplies the model, a function that turns text into token IDs, and its optimiser settings; `runner.py` does the rest.
