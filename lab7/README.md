# Lab 7 — Classifying GitHub Issues with an LSTM

**Task:** read an issue's title and body and decide whether it is a `bug`, `feature`, `question` or `documentation` issue. This is the triage step a project team does by hand.

[Lab 8](../lab8/README.md) solves the same task with a transformer and compares the two. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the pipeline.

**Result:** trained on 100K issues, the LSTM scores **0.724 macro-F1** and **0.846 micro-F1** on the 142,320-issue official test set.

## 1. Data

[NLBSE'23 issue report classification](https://github.com/nlbse2023/issue-report-classification): 1,275,881 training and 142,320 test issues, each with one label.

| Class | Share of test set |
|---|---|
| bug | 52.5% |
| feature | 37.1% |
| question | 6.0% |
| documentation | 4.4% |

The classes are very uneven, so **macro-F1** (every class counts equally) is the main score. Micro-F1 equals accuracy here, and always answering `bug` would already score 0.525.

### Preparation (`src/data.py`)

- Input text is the title and body only. Bodies are cut at 4,000 characters.
- **Leak removal:** 27,750 training issues were dropped because their issue ID or text also appears in the test set, and 38,451 more as repeats within training.
- Nested stratified training sets of **10K, 30K and 100K** issues (each contains the smaller ones), plus 10K for validation. Split seed 42.
- The test set is used unchanged.
- The chosen training and validation IDs are saved in `output/split_manifest.json`.

## 2. Model

| Part | Setting |
|---|---|
| Tokens | lower-cased words and punctuation runs, first 256 per issue |
| Vocabulary | up to 30,000, built only from the training set in use |
| Embedding | 128 dimensions, learned from scratch |
| LSTM | 2 layers, bidirectional, 256 units per direction, dropout 0.3 |
| Output | mean and max pooling over time, then a linear layer |
| Parameters | 6,211,588 (at 100K) |
| Training | Adam, learning rate 0.001, batch 64, mixed precision, gradient clipping 1.0 |
| Stopping | best validation macro-F1; stop after 2 epochs without improvement, at most 10 |

These settings were chosen once and not tuned.

## 3. How to run

From the repository root (Labs 7 and 8 share one environment):

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r lab8/src/requirements.txt

python3 lab7/src/download_data.py      # about 1.8 GB on disk, into lab7/data/raw/
.venv/bin/python lab7/src/main.py      # about 14 minutes on an RTX 4050 laptop GPU
```

The dataset server is slow, its speed varies, and it cannot resume a download. Finished training runs are saved in `output/runs/` and skipped next time; delete that folder to retrain from scratch.

## 4. Correctness checks

| Check | Result |
|---|---|
| No issue is in more than one of train, validation and test | pass |
| Loss before training is close to ln 4 = 1.386 | 1.369 |
| Can memorise one batch of 64 issues | 100% after 58 steps |
| Beats always answering `bug` (micro-F1 0.525) by a clear margin | pass, all 9 runs |

## 5. Results

Mean ± standard deviation over 3 seeds, on the full test set.

| Training issues | Macro-F1 | Micro-F1 | Training time | Peak GPU memory |
|---|---|---|---|---|
| 10K | 0.610 ± 0.011 | 0.785 ± 0.017 | 17 s | 451 MB |
| 30K | 0.683 ± 0.010 | 0.820 ± 0.010 | 42 s | 452 MB |
| 100K | **0.724 ± 0.005** | **0.846 ± 0.002** | 130 s | 452 MB |

F1 by class:

| Training issues | bug | feature | question | documentation |
|---|---|---|---|---|
| 10K | 0.849 | 0.786 | 0.391 | 0.414 |
| 30K | 0.876 | 0.818 | 0.484 | 0.554 |
| 100K | 0.893 | 0.847 | 0.548 | 0.607 |

![learning curves](output/validation_curves.png)

![confusion matrix](output/confusion_matrix.png)

## 6. Observations

1. **Data helps a lot.** Going from 10K to 100K issues raises macro-F1 by 0.11.
2. **The rare classes are the hard ones.** `question` and `documentation` gain the most from extra data but stay far behind `bug` and `feature`. In the confusion matrix (seed 0), 26% of true questions are called bugs and 29% of true documentation issues are called features.
3. **It overfits quickly.** At 100K the best epoch is the 2nd or 3rd, while training loss keeps falling.
4. **The score is sensible.** The competition page reports micro-F1 0.851 for fastText trained on the full 1.28M issues; this LSTM reaches 0.846 on 100K.

## 7. Limitations

- Some issues give their label away, for example a title starting `[BUG]` or a template line naming the type. These are left in because real issues look like that.
- Labels come from the projects' own tagging and are not checked.
- No hyperparameter search and no pretrained word vectors.
- 3 seeds vary initial weights and batch order only; the data split is fixed.
- The test set contains some repeated issues; it is used as published.
- The learning-curve figure shows only the epochs that all 3 seeds ran.

## 8. Files

| Path | Contents |
|---|---|
| `src/download_data.py` | Fetches the dataset |
| `src/data.py` | Leak removal and splits (used by Lab 8 too) |
| `src/lstm_model.py` | Vocabulary and model |
| `src/engine.py`, `src/metrics.py`, `src/measure.py`, `src/checks.py`, `src/runner.py` | Training, scoring, cost measurement, checks and the size × seed loop (used by Lab 8 too) |
| `src/measure_lstm.py` | Measures the saved model in a separate process |
| `src/plots.py`, `src/main.py` | Figures and entry point |
| `output/summary.csv`, `output/runs/` | Averages, and one file per training run |
| `output/computation.json` | Model size, inference speed and memory, compared in [Lab 8](../lab8/README.md) |
| `output/split_report.json`, `output/split_manifest.json` | What was removed and which issues were chosen |
| `output/correctness_report.json`, `output/run_log.txt` | Checks and console output |
