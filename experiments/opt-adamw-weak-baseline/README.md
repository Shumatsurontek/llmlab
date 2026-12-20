# opt-adamw-weak-baseline

Is the lab's AdamW baseline (learning rate 1e-3, weight decay 0.1) under-tuned? If it is, every comparison
made against it flatters the alternative. Backlog entry: `research/axes/04-optimizers/`.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog).** The best cell of a 6 x 3 grid over learning rate and weight decay lowers final validation
  loss by at least 0.03 nats per byte against the baseline cell, 3-seed means.
- **Prediction.** H1 holds, by 0.05 to 0.15 nats; the best learning rate is between 2e-3 and 6e-3; weight
  decay moves the result by less than 0.01 nats at this token budget.

## Envelope

| quantity | bound |
|---|---|
| grid | learning rate in {3e-4, 1e-3, 2e-3, 3e-3, 6e-3, 1e-2} x weight decay in {0, 0.1, 0.3} x seeds {1, 2, 3} = 54 runs |
| per run | 854,272 parameters, 16,384,000 tokens, warmup 100 steps, cosine to 10 % |
| wall clock | 180 s per run, enforced; about 35 s expected, so about 32 min in total |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20: 54 runs, 31 minutes. Final validation loss in nats per byte, mean of 3 seeds
(standard deviation in brackets):

| learning rate | weight decay 0 | weight decay 0.1 | weight decay 0.3 |
|---|---|---|---|
| 3e-4 | 2.170 (0.008) | 2.171 (0.008) | 2.174 (0.007) |
| 1e-3 | 1.827 (0.013) | **1.833 (0.021)** baseline | 1.838 (0.017) |
| 2e-3 | 1.663 (0.006) | 1.666 (0.007) | 1.677 (0.003) |
| 3e-3 | 1.609 (0.006) | 1.604 (0.003) | 1.610 (0.004) |
| 6e-3 | 1.572 (0.009) | 1.567 (0.012) | **1.551 (0.012)** best |
| 1e-2 | 1.585 (0.006) | 1.571 (0.006) | 1.556 (0.004) |

The smallest difference of 3-seed means that `core-noise-floor` allows to read is 0.023 nats.

- **H1 held, by ten times its threshold**: the best cell is 0.282 nats below the baseline (threshold 0.03).
  I predicted 0.05 to 0.15; the baseline was worse than I thought. The lab's first three experiments,
  which all used learning rate 1e-3, measured an under-trained model.
- **The predicted learning-rate range held**: the best rate is 6e-3, the top of the predicted 2e-3 to 6e-3.
- **The prediction on weight decay failed at high learning rates**: decay moves the loss by less than 0.014
  nats up to 3e-3, but by 0.022 at 6e-3 and 0.029 at 1e-2, where more decay is better.
- **The optimum is not bracketed.** 6e-3 and 1e-2 at decay 0.3 differ by 0.006 nats, inside the noise, and
  0.3 is the largest decay tried: the best decay may lie above the grid. What the grid establishes is a
  region, learning rate 6e-3 to 1e-2 with decay 0.3 or more, not a point.
- Baseline adopted for the next experiments at this size and budget: learning rate 6e-3, weight decay 0.3.
- The cell spread also varies: the baseline cell has the largest standard deviation of the grid (0.021),
  the cells around the optimum 0.004 to 0.012. The noise floor measured at 1e-3 overstates the noise of
  the tuned configuration.

## Does not show

- The best cell is tuned on the validation split that also reports it; with 18 cells the selection bias is
  small against a 0.03 threshold but not zero.
- Nothing about other token budgets, model sizes or schedules: the optimum learning rate moves with all three.
- beta1, beta2, epsilon, warmup length and gradient clipping are not tuned.

## Verification

```
$ uv run llmlab run experiments/opt-adamw-weak-baseline
$ uv run python experiments/opt-adamw-weak-baseline/report.py
```
