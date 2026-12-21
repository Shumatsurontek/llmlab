# opt-warmup-beta2-schedule

Backlog entry of the optimizer axis (`research/axes/04-optimizers/`), reduced. Question: when is warmup
needed? The backlog's claim is that it protects AdamW when the second-moment average is slow (beta2 0.999)
and the learning rate is high, and matters little otherwise.

Runs: AdamW on the lab's 0.85M-parameter byte model, Shakespeare, 16,384,000 bytes per run, weight decay
0.3, cosine decay to 10 % of the peak, 3 seeds per cell.

- At three times the tuned peak rate (1.8e-2): warmup of 0, 10, 100 and 300 steps x beta2 0.95 and 0.999.
- At the tuned rate (6e-3): warmup of 0 and 100 steps x the same two beta2.

Cut from the backlog: the linear-to-zero and constant schedules (the core loop has one schedule), the
10- and 300-step warmups at the tuned rate, and the pre-clip gradient norm, which the core loop does not
report. 36 runs instead of 144. A diverged run is recorded as diverged.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog).** At 1.8e-2 with beta2 0.999, no warmup ends at least 0.05 nats worse than 100 warmup
  steps, or diverges. Prediction: a gap between 0.05 and 0.50, no divergence, because the gradient is
  clipped at norm 1.
- **H2 (backlog, threshold raised to the noise floor).** At 1.8e-2 with beta2 0.95, the same gap is below
  0.023 nats. The backlog says 0.02, which 3 seeds cannot resolve. Prediction: it holds, but barely
  readable: `opt-adamw-grid-extension` measured a seed standard deviation of 0.022 at 2e-2.
- **H3.** At the tuned rate, no warmup and 100 steps differ by less than 0.023 nats for both beta2.
- **H4.** At the tuned rate with 100 warmup steps, beta2 0.999 is worse than 0.95 by more than 0.023 nats.
  Prediction: between 0.02 and 0.10.
- **Check.** The cell 6e-3, 100 steps, beta2 0.95 is the lab baseline: its 3-seed mean lands between
  1.5390 and 1.5660, the range of the three recorded 3-seed means widened by 0.008.

## Envelope

| quantity | bound |
|---|---|
| runs | 12 cells x 3 seeds = 36, 16,384,000 bytes each |
| wall clock | 180 s per run and 4,000 s for the script, both enforced; 34.3 s per run measured on a quiet machine, about 21 min. A first attempt bounded at 2,100 s was stopped by that bound with nothing written: CPU pilots of other experiments were running, and the script printed no progress, so the loaded rate is only known to be above 58 s per run |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20, second attempt: 36 runs in 1,245 s on a quiet machine, none diverged. The first attempt
wrote nothing (see the envelope).

3-seed means of the final validation loss, in nats; seed standard deviation in brackets.

| peak rate | warmup steps | beta2 0.95 | beta2 0.999 |
|---|---|---|---|
| 6e-3 | 0 | 2.1090 (0.111) | 2.2170 (0.071) |
| 6e-3 | 100 | 1.5516 (0.017) | 1.5647 (0.011) |
| 1.8e-2 | 0 | 2.0022 (0.053) | 2.4475 (0.016) |
| 1.8e-2 | 10 | 1.9267 (0.126) | 2.3730 (0.083) |
| 1.8e-2 | 100 | 1.5639 (0.006) | 1.5827 (0.011) |
| 1.8e-2 | 300 | 1.5624 (0.004) | 1.5753 (0.005) |

- **H1 held, beyond the predicted interval.** At 1.8e-2 and beta2 0.999, no warmup is 0.8647 nats worse
  than 100 steps (predicted 0.05 to 0.50). Nothing diverged, as predicted.
- **H2 failed.** At 1.8e-2 and beta2 0.95 the same gap is 0.4383 nats, not below 0.023. A lower beta2
  halves the cost of skipping warmup; it does not remove it.
- **H3 failed.** At the tuned rate, no warmup costs 0.5574 nats (beta2 0.95) and 0.6523 (beta2 0.999). I
  expected warmup to matter only above the tuned rate; it is the largest effect in the grid at both rates.
- **H4 failed.** With 100 warmup steps at the tuned rate, beta2 0.999 is 0.0131 nats worse than 0.95, below
  the 0.023 threshold. The sign is the same in all four cells with at least 100 warmup steps (0.013 to
  0.019), which three seeds per cell cannot turn into a finding.
- **Check held.** The baseline cell lands at 1.5516, inside 1.5390 to 1.5660.

What the loss curves add: runs without warmup do not blow up, they start late. For seed 1 at 6e-3 the
validation loss is 2.54, 2.46, 2.18, 2.05 at steps 250 to 1,000 without warmup, against 2.15, 1.72, 1.60,
1.54 with 100 steps; it is still falling at the end. Ten warmup steps are not enough (1.93 and 2.37 at
1.8e-2). Between 100 and 300 steps nothing is readable (at most 0.007 nats), and with warmup the loss at
three times the tuned rate is within 0.012 to 0.018 nats of the tuned rate: warmup, not the peak rate, is
what the 1,000-step budget is sensitive to.

## Does not show

- Anything about other schedules, or about warmup at more than 1,000 steps or larger models.
- The mechanism: no gradient or update norms are recorded.
- Whether the runs without warmup catch up with a longer budget: their loss is still falling at step 1,000,
  so the gap is a cost at this budget, not a final quality.
- Where the minimum useful warmup lies between 10 and 100 steps.
- A tuned comparison: weight decay and beta1 are fixed at the baseline's values for every cell.

## Verification

```
$ uv run llmlab run experiments/opt-warmup-beta2-schedule
$ uv run python experiments/opt-warmup-beta2-schedule/report.py
```
