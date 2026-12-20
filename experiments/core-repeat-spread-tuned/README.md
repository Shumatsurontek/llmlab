# core-repeat-spread-tuned

`core-noise-floor` measured how far two runs with the same seed drift apart on MPS: 0.0029 nats, at
learning rate 1e-3. `opt-adamw-grid-extension` then repeated a cell of `opt-adamw-weak-baseline` at the
tuned setting (learning rate 6e-3, weight decay 0.3) with the same seeds and landed 0.0046, 0.0109 and
0.0057 nats away, all three higher, with the core code changed in between (timer and fingerprint fixes that
should not touch the numbers). Either same-seed repeats spread more at a higher learning rate, or the code
change moved the results. This run separates the two: 4 repeats of seed 1 and 4 of seed 2, one process,
one code version.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (the spread grows with the learning rate).** For each seed, the range of the 4 repeats is above
  0.0029 nats. Prediction: between 0.005 and 0.015.
- **H2 (no drift between code versions).** For each seed, the value recorded by `opt-adamw-weak-baseline`
  (1.5520 for seed 1, 1.5376 for seed 2) lies within the range of the 4 repeats widened by 0.003 nats on
  each side. If both fall below the widened range, the code change moved the numbers and must be found.

## Envelope

| quantity | bound |
|---|---|
| runs | 2 seeds x 4 repeats = 8, at learning rate 6e-3 and weight decay 0.3 |
| per run | 854,272 parameters, 16,384,000 tokens |
| wall clock | 180 s per run, enforced; 34.3 s per run measured in `opt-adamw-grid-extension`, so about 5 min |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 8 runs, 34.3 s each, on the core code that ran `opt-adamw-grid-extension`.

| seed | 4 repeats (nats) | range | value in `opt-adamw-weak-baseline` | value in `opt-adamw-grid-extension` |
|---|---|---|---|---|
| 1 | 1.5475, 1.5509, 1.5519, 1.5534 | 0.0060 | 1.5520, inside | 1.5567, outside |
| 2 | 1.5367, 1.5384, 1.5401, 1.5408 | 0.0041 | 1.5376, inside | 1.5485, outside |

- **H1 held as written, and proves less than intended.** Both ranges are above 0.0029, but seed 2 is below
  the predicted 0.005, and a range of 4 against a range of 3 is not a comparison of spreads. Pooling every
  recorded run of this cell (7 per seed for seeds 1 and 2, across four experiments) gives a standard
  deviation of 0.003 to 0.004 nats and a range of 0.009 to 0.012. Whether the spread grows with the
  learning rate is not shown.
- **H2 held.** The values recorded before the code change fall inside the repeats made after it. The fixes
  did not move the numbers.
- **Not predicted.** The two values of `opt-adamw-grid-extension` fall outside the widened range, on the
  same code and the same configuration, 0.003 and 0.008 nats above the highest repeat. The cause is not
  known. Those runs were the first three of their sweep and ran while other jobs used the machine; that is
  an observation, not an explanation.

Reading: a run at a fixed seed is reproducible to about 0.004 nats most of the time and to about 0.012 in
the worst recorded case. Seeds still matter more than repeats (0.013 nats between per-seed means). The
0.023 threshold for 3-seed means stands: the two sweeps' 3-seed means differ by 0.007 and 0.004 on their
shared cells. What does not stand is reading a single pair of runs at equal seed as a paired comparison.

## Does not show

- The spread at any other learning rate, model size or step count, nor on CUDA.
- With 4 repeats the range underestimates the spread a longer series would show.
- Which operation is non-deterministic.

## Verification

```
$ uv run llmlab run experiments/core-repeat-spread-tuned
$ uv run python experiments/core-repeat-spread-tuned/report.py
```
