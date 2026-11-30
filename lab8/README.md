# Lab 8 — The Same Task with a Transformer (DistilBERT)

**Task:** the same as [Lab 7](../lab7/README.md): read a GitHub issue's title and body and decide whether it is a `bug`, `feature`, `question` or `documentation` issue. Here an open-source pretrained transformer, [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased), is fine-tuned and compared with Lab 7's LSTM. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the pipeline.

**Result:** on 100K training issues DistilBERT scores **0.749 macro-F1** against the LSTM's **0.724**, and costs about **10 times** more in size and training time. Its advantage is much larger when training data is small.

## 1. What is held equal

| Same for both labs | Different |
|---|---|
| Training, validation and test issues (checked by ID) | Tokens: words for the LSTM, subword pieces for DistilBERT |
| Leak removal and input text | Starting point: random weights vs pretrained |
| Training loop, early stopping rule, mixed precision | Optimiser, batch size and epoch limit, set to suit each model |
| Scoring code, 3 seeds, 142,320 test issues | |
| Cost measurement code and machine (RTX 4050 laptop GPU, 6 GB) | |

Lab 8 imports Lab 7's code for data, training, scoring and measurement. The dataset and its preparation are described in [Lab 7](../lab7/README.md#1-data).

## 2. Model

| Part | Setting |
|---|---|
| Network | DistilBERT, 6 transformer layers, with a new 4-class head |
| Input | first 256 subword pieces, lower-cased |
| Parameters | 66,956,548, all fine-tuned |
| Training | AdamW, learning rate 2e-5, weight decay 0.01, 10% warm-up then linear decay |
| Batch | 32 |
| Stopping | best validation macro-F1; stop after 1 epoch without improvement, at most 3 |

These are common fine-tuning values. They were chosen once and not tuned.

## 3. How to run

Set up the environment and download the data as in [Lab 7](../lab7/README.md#3-how-to-run). Run Lab 7 first, because Lab 8 reads its split manifest and results.

```bash
.venv/bin/python lab8/src/main.py      # about 2 hours on an RTX 4050 laptop GPU
```

The pretrained weights are downloaded from Hugging Face on the first run. Finished training runs are saved in `output/runs/` and skipped next time; delete that folder to retrain from scratch. The trained model is not in git, so a fresh clone keeps the committed `output/computation.json`.

## 4. Correctness checks

| Check | Result |
|---|---|
| Same training and validation issues as Lab 7 | pass |
| Loss before training is close to ln 4 = 1.386 | 1.475 (allowed difference 0.15) |
| Can memorise one batch of 32 issues | 100% after 43 steps |
| Beats always answering `bug` (micro-F1 0.525) by a clear margin | pass, all 9 runs |

## 5. Prediction quality

Mean ± standard deviation over 3 seeds, on the full test set.

| Training issues | LSTM macro-F1 | DistilBERT macro-F1 | LSTM micro-F1 | DistilBERT micro-F1 |
|---|---|---|---|---|
| 10K | 0.610 ± 0.011 | **0.707** ± 0.003 | 0.785 ± 0.017 | **0.848** ± 0.001 |
| 30K | 0.683 ± 0.010 | **0.734** ± 0.002 | 0.820 ± 0.010 | **0.858** ± 0.001 |
| 100K | 0.724 ± 0.005 | **0.749** ± 0.001 | 0.846 ± 0.002 | **0.867** ± <0.001 |

![F1 against training size](output/compare_f1_vs_size.png)

F1 by class at 100K:

| Model | bug | feature | question | documentation |
|---|---|---|---|---|
| LSTM | 0.893 | 0.847 | 0.548 | 0.607 |
| DistilBERT | 0.909 | 0.873 | 0.571 | 0.645 |

![F1 by class](output/compare_per_class_f1.png)

## 6. Computation

Training figures are for 100K issues, averaged over 3 seeds. Inference figures come from one saved model each, measured in a fresh process, from raw text to answer.

| Measure | LSTM | DistilBERT | DistilBERT ÷ LSTM |
|---|---|---|---|
| Parameters | 6.2 M | 67.0 M | 10.8 |
| Size on disk | 23.7 MB | 255.5 MB | 10.8 |
| Training time | 130 s | 1,276 s (21 min) | 9.8 |
| Epochs run | 4.3 | 3.0 | 0.7 |
| Training speed, issues/s | 3,326 | 235 | 0.07 |
| Training peak GPU memory | 452 MB | 2,538 MB | 5.6 |
| GPU throughput, full precision, batch 64, issues/s | 4,415 | 229 | 0.05 |
| GPU throughput, half precision, batch 64, issues/s | 6,357 | 576 | 0.09 |
| Inference peak GPU memory, full precision | 228 MB | 797 MB | 3.5 |
| GPU latency, one issue | 2.3 ms | 4.1 ms | 1.8 |
| CPU latency, one issue, 4 threads | 4.6 ms | about 40 ms | about 9 |

![computation comparison](output/compare_computation.png)

## 7. Observations

1. **Pretraining matters most when labels are scarce.** DistilBERT's macro-F1 lead is 0.097 at 10K, 0.051 at 30K and 0.025 at 100K.
2. **Ten times fewer labels, similar accuracy.** DistilBERT on 10K issues reaches micro-F1 0.848, level with the LSTM on 100K (0.846). Its macro-F1 is still lower (0.707 vs 0.724), so it is weaker on the rare classes.
3. **With equal training time the LSTM does better.** DistilBERT on 10K and the LSTM on 100K each train for about 130 s, and score 0.707 and 0.724 macro-F1. This only helps if the extra 90K labelled issues already exist.
4. **The hard classes stay hard.** `question` and `documentation` remain far behind with either model. In DistilBERT's confusion matrix (seed 0), 32% of true questions are still called bugs.
5. **Cost depends on how the model is served.** On a GPU, one issue at a time, the gap is under 2×. On a CPU it is about 9×, and in full-precision batches about 19×. Half precision brings the batch gap down to about 11×.
6. **Batching barely helps DistilBERT in full precision** (4.4 ms per issue in batches of 64, 4.1 ms alone). The timed issues were batched in random order, so nearly every batch held a long issue and was padded to the full 256 pieces. Grouping issues by length would likely help.
7. **The score is sensible.** The [competition page](https://github.com/nlbse2023/issue-report-classification) reports micro-F1 0.891 for RoBERTa trained on the full 1.28M issues; DistilBERT, a smaller model, reaches 0.867 on 100K.

**Which to use:** with only a few thousand labelled issues, DistilBERT. With 100K or more and a limit on memory or CPU time, the LSTM gives up 0.025 macro-F1 for a model a tenth of the size. A single project's issue tracker would find either one fast enough.

![DistilBERT learning curves](output/validation_curves.png)

![DistilBERT confusion matrix](output/confusion_matrix.png)

## 8. Limitations

- **Epoch limit:** every DistilBERT run used all 3 epochs, and validation macro-F1 was still rising slightly at 10K and 100K. More epochs might add a little.
- **Input length:** 256 subword pieces cover less text than the LSTM's 256 words, which puts DistilBERT at some disadvantage on long issues.
- **Tuning:** neither model was tuned, so a tuned version of either could narrow or widen the gap.
- **Batch size:** 32 for DistilBERT and 64 for the LSTM, so training speed and memory are for each model's own setup.
- **GPU memory:** the figures count memory held by tensors. PyTorch reserves more than that, and during DistilBERT training it sometimes filled the 6 GB card and had to free and retry (the warnings in `output/run_log.txt`).
- **Timings** are from one laptop. CPU latency varied by about 10% between repeats.
- **Seeds** vary initial head weights and batch order only; the data split is fixed.
- Lab 7's [data limitations](../lab7/README.md#7-limitations) apply here too, including issues whose title or template gives the label away.

## 9. Files

| Path | Contents |
|---|---|
| `src/distilbert_model.py` | Tokeniser, model and optimiser settings |
| `src/main.py` | Entry point |
| `src/measure_distilbert.py` | Measures the saved model in a separate process |
| `src/compare.py` | Comparison tables and figures |
| `output/summary.csv`, `output/runs/` | Averages, and one file per training run |
| `output/computation.json` | Model size, inference speed and memory |
| `output/comparison_quality.csv`, `output/comparison_computation.csv` | LSTM against DistilBERT |
| `output/correctness_report.json`, `output/run_log.txt` | Checks and console output |
