# Lab 6 — Same 30 Hidden Nodes, Different Depths

**Question:** if the total number of hidden nodes stays at 30, how does the way they are split into layers change the speed at which the network reaches a given accuracy?

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the pipeline diagram.

**Short answer on this task:** all four layouts end at about the same accuracy. The single 30-node layer needed the most epochs to get there at every target and every learning rate tried. `10-10-10` needed the fewest epochs (or tied) to reach 95%. Five layers cost more time per epoch, so their advantage in epochs does not fully carry over to seconds.

## 1. Task and data

Classify 2D points into three interleaved spiral arms. The data is generated in code (`src/data.py`), so there is nothing to download.

- 500 points per class. Radius grows from 0 to 1 while the angle sweeps 4 radians, with Gaussian angle noise (standard deviation 0.4).
- Stratified split: 1050 train, 225 validation, 225 test.
- Features standardised with the training-set mean and standard deviation.

![dataset](output/dataset.png)

## 2. Networks

| Hidden layers | Hidden nodes | Trainable parameters |
|---|---|---|
| `30` | 30 | 183 |
| `15-15` | 30 | 333 |
| `10-10-10` | 30 | 283 |
| `6-6-6-6-6` | 30 | 207 |

Equal node count does **not** mean equal parameter count, because parameters depend on the connections between neighbouring layers.

Settings shared by all layouts: tanh activation, Xavier-uniform weights (output layer scaled by 0.1), zero biases, cross-entropy loss, Adam, batch size 64, 500 epochs. For a given seed, every layout sees the same batch order.

## 3. How to run

From the `lab6` directory:

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r src/requirements.txt
.venv/bin/python src/main.py
```

A full run (checks, 120 training runs, plots) takes about 6–7 minutes on CPU and overwrites `output/`. Accuracies and epoch counts reproduce exactly on the same machine and library versions (checked with two runs). Times in seconds will differ.

## 4. Correctness checks

Run before any experiment; the pipeline stops if one fails. Full details are in `output/correctness_report.json`.

| Check | What it shows | Result |
|---|---|---|
| Structure | 30 hidden nodes, parameter count equals the hand formula, output shape is (N, 3) | pass, all layouts |
| Initial loss | An untrained network is at chance level, loss ≈ ln 3 = 1.099 | 1.078 to 1.140 |
| Gradient check | Autograd matches finite differences (`torch.autograd.gradcheck`, float64) | pass, all layouts |
| Overfit 30 points | Model and training loop can memorise a small batch | 100% in 74 to 136 steps |
| Reproducibility | Same seed gives the same loss history | pass, all layouts |
| Beats a linear model | The hidden layer does real work (`30` only) | test accuracy 97.8% vs 47.1% |

The initial-loss check caught a real problem during development: with ordinary Xavier weights on the output layer, `10-10-10` started at a loss of 1.73, that is, confidently wrong before training. Scaling the output-layer weights by 0.1 for **all** layouts fixed it.

## 5. Method for "how fast"

- **Target reached** = the first epoch at which validation accuracy is at least 80%, 90% or 95%.
- Each layout is trained with **10 seeds** (initial weights and batch order); tables show medians.
- **Seconds** count the training loop only, on one CPU thread, with layout order rotated between seeds.
- The experiment is repeated at learning rates 0.003, 0.01 (main) and 0.03.
- The noise level was chosen using **only** the `30` baseline (noise 0.2, 0.3 and 0.4 were tried) so that 95% was reachable but not trivial, then frozen. No layout was tuned individually.

## 6. Results

All 10 seeds of every layout reached every target at every learning rate.

### Learning rate 0.01 (medians of 10 seeds)

| Hidden layers | Parameters | Epochs to 80% | to 90% | to 95% | Seconds to 95% | ms per epoch | Final val. accuracy | Test accuracy |
|---|---|---|---|---|---|---|---|---|
| `30` | 183 | 10 | 15.5 | 31.5 | 0.109 | 3.6 | 96.9% | 97.8% |
| `15-15` | 333 | 5 | 9 | 15 | 0.064 | 4.3 | 97.3% | 98.2% |
| `10-10-10` | 283 | 4 | 6 | **10** | **0.052** | 5.2 | 97.1% | 98.0% |
| `6-6-6-6-6` | 207 | 4 | 8 | 15 | 0.105 | 6.9 | 96.4% | 97.6% |

### Reaching 95% at the three learning rates

Median epochs, with the fastest and slowest seed in brackets.

| Hidden layers | lr 0.003 | lr 0.01 | lr 0.03 |
|---|---|---|---|
| `30` | 87 (74–102) | 31.5 (23–42) | 18.5 (12–23) |
| `15-15` | 38 (30–44) | 15 (10–20) | **7.5** (5–10) |
| `10-10-10` | **24.5** (13–40) | **10** (6–17) | **7.5** (4–10) |
| `6-6-6-6-6` | 28 (13–53) | 15 (8–27) | 10.5 (8–39) |

![validation accuracy](output/validation_accuracy.png)

![time to target](output/time_to_target.png)

![decision boundaries](output/decision_boundaries.png)

## 7. Observations

1. **Final accuracy hardly depends on the layout.** At learning rate 0.01 the medians lie within 1 point on validation and test. With 225 points, one point of accuracy is about two samples, so these gaps are too small to rank the layouts.
2. **Depth speeds up learning in epochs.** `30` was the slowest at every target and learning rate. To reach 95% at 0.01 it needed about twice the epochs of `15-15` and three times those of `10-10-10`.
3. **More depth is not always better.** `6-6-6-6-6` was no faster than `10-10-10` to 95% at any of the three learning rates.
4. **Epochs and seconds tell different stories.** Each extra layer adds computation per epoch (3.6 ms for one layer, 6.9 ms for five). At 0.01, `6-6-6-6-6` needed half the epochs of `30` but about the same time (0.105 s vs 0.109 s). At 0.03 it was slower in seconds than `30`.
5. **Parameter count alone does not explain the speed.** `6-6-6-6-6` has only 24 more parameters than `30` yet needs far fewer epochs, and `15-15` has the most parameters but is not the fastest.
6. **The deepest, narrowest network is the least steady.** Its spread across seeds is wide, and at 0.03 its median final validation accuracy fell to 95.1% (others about 97%). At 0.01, after first reaching 95% it dropped back below in 7.6% of later epochs, against 1–2.5% for the others.

A likely reason for observation 2 is that stacked layers compose non-linear transformations, which suits a boundary that winds around itself. This experiment does not test that explanation.

## 8. Limitations

- One small synthetic task and one data split. The ranking may not carry over to other problems, especially ones with many input features, where splitting the nodes changes the parameter count very differently.
- Parameter counts differ between layouts; there is no parameter-matched control.
- Only tanh and Adam were tested, with three learning rates and no per-layout tuning.
- "First epoch that reaches the target" does not require the accuracy to stay there.
- Times are fractions of a second and depend on the machine and its load: a repeat run was about 20% faster overall. Trust the epoch counts more than the seconds.
- 10 seeds and no formal significance test, so small differences (such as 15 vs 10 epochs, with overlapping ranges) are only indicative.

## 9. Files

| Path | Contents |
|---|---|
| `src/main.py` | Entry point, runs all steps |
| `src/data.py` | Spiral generation, split, standardisation |
| `src/model.py` | Builds a network from a list of hidden-layer sizes |
| `src/correctness.py` | The checks in section 4 |
| `src/train.py` | One training run with per-epoch history |
| `src/experiment.py` | Layouts × seeds × learning rates, summary tables |
| `src/plots.py` | Figures |
| `output/runs.csv` | One row per training run (120) |
| `output/summary.csv` | One row per learning rate, layout and target |
| `output/history.csv` | Per-epoch history at learning rate 0.01 |
| `output/correctness_report.json` | Results of the checks |
| `output/*.png` | Dataset, accuracy curves, time to target, decision boundaries |
