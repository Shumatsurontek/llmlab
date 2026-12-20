# opt-adamw-grid-extension

`opt-adamw-weak-baseline` found its best cell, learning rate 6e-3 and weight decay 0.3, on the edge of its
grid: 0.3 was the largest decay tried, and 1e-2 was within noise of 6e-3. This experiment extends the grid
upward until the loss rises again, so that the baseline is a bracketed optimum and not an edge.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1.** The optimum is bracketed in learning rate: at 2e-2 the 3-seed mean loss is more than 0.023 nats
  above the best cell of this grid, at every weight decay.
- **H2.** The optimum is bracketed in weight decay: at learning rate 6e-3, decay 1.0 is worse than the best
  decay at that rate by more than 0.023 nats.
- **H3.** Nothing here beats the current baseline by a readable margin: the best cell is less than 0.023
  nats below the repeated 6e-3 / 0.3 cell. Prediction: best mean between 1.53 and 1.56.
- **Check.** The repeated cell reproduces `opt-adamw-weak-baseline` (1.5507) within 0.01 nats.

## Envelope

| quantity | bound |
|---|---|
| grid | learning rate in {6e-3, 1e-2, 1.5e-2, 2e-2} x weight decay in {0.3, 0.6, 1.0} x seeds {1, 2, 3} = 36 runs |
| per run | 854,272 parameters, 16,384,000 tokens, warmup 100 steps, cosine to 10 % |
| wall clock | 180 s per run, enforced; 34.4 s per run measured in `opt-adamw-weak-baseline`, so about 21 min |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 36 runs, 34.3 s each. Mean (standard deviation over 3 seeds) of the validation loss in
nats per byte:

| learning rate | decay 0.3 | decay 0.6 | decay 1.0 |
|---|---|---|---|
| 6e-3 | 1.5577 (0.0098) | 1.5578 (0.0088) | 1.5720 (0.0109) |
| 1e-2 | 1.5528 (0.0039) | **1.5428 (0.0039)** | 1.5649 (0.0076) |
| 1.5e-2 | 1.5699 (0.0080) | 1.5760 (0.0057) | 1.5954 (0.0311) |
| 2e-2 | 1.5730 (0.0222) | 1.5929 (0.0428) | 1.6938 (0.0217) |

- **H1 held.** At 2e-2 the loss is 0.030, 0.050 and 0.151 nats above the best cell, for decay 0.3, 0.6 and
  1.0. The learning rate is bracketed. The margin at decay 0.3 is thin against that cell's own spread (0.022).
- **H2 failed.** At 6e-3, decay 1.0 is 0.014 nats above the best decay, below the 0.023 threshold. Decay is
  not readably bracketed at that rate, nor at 1e-2 (0.022). It only matters at 2e-2 (0.121).
- **H3 held.** The best cell, 1e-2 and 0.6, is 0.015 nats below the repeated baseline cell: not readable.
  Its mean, 1.5428, is inside the predicted 1.53 to 1.56.
- **Check held on the mean, not per seed.** The repeated cell gives 1.5577 against 1.5507 (+0.0071). Seed by
  seed the two sweeps differ by +0.0046, +0.0109 and +0.0057. The other shared cell, 1e-2 and 0.3, differs
  by -0.0114, +0.0021 and -0.0014. `core-repeat-spread-tuned` follows this up.

Reading: the loss is flat, within noise, over learning rate 6e-3 to 1e-2 and decay 0.3 to 0.6, and rises
past 1.5e-2. The baseline stays at 6e-3 and 0.3: the best cell does not beat it by a readable margin, and
changing it would orphan the comparisons already recorded against it.

## Does not show

- The optimum at any other model size, token budget or schedule; a short run favours a high learning rate.
- Anything about beta1, beta2, epsilon, warmup or clipping, all fixed.
- The best cell is selected on the validation windows that report it.
- A run that diverges raises and the sweep writes no result: if that happens, the divergent rate is the
  finding and the grid is rerun without it under a new experiment id.

## Verification

```
$ uv run llmlab run experiments/opt-adamw-grid-extension
$ uv run python experiments/opt-adamw-grid-extension/report.py
```
