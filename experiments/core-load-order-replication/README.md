# core-load-order-replication

`core-load-sensitivity` found that each of 6 runs made under CPU load ended below the quiet run of the same
seed made just before it, by 0.0123 nats on average. I had predicted no effect, no mechanism is known, and
the design could not separate "under load" from "second run of the pair". This experiment repeats the test
with twice the pairs and the order alternating: in half of the pairs the loaded run comes first.

Same cell as before: learning rate 6e-3, weight decay 0.3, 1,000 steps on the 1 MB corpus, seeds 1 and 2.

## Hypothesis

Written before the run, on 2026-12-20, after reading the result of `core-load-sensitivity`.

- **H1 (the shift replicates).** Over the 12 pairs, the mean of loaded minus quiet is at most -0.006 nats
  and at least 2.2 standard errors from zero (the two-sided 5 % point for 11 degrees of freedom).
  Prediction: I do not know. If the first result is real, the mean is near -0.012; if it came from six
  pairs or from the order, it is near zero. I put the odds near even.
- **H2 (position does not matter).** The mean of second minus first of a pair, whatever the condition, is
  below 0.006 nats in absolute value. If H1 fails and H2 fails, the first result was an effect of order.
- **H3 (the load is real).** Loaded runs train at least 5 % slower than quiet ones; 14.5 and 16.1 % were
  measured.

What each outcome changes. If H1 holds, the loss of a run depends on what else the machine is doing: arms
of a comparison must run interleaved in one script, and a number read from an earlier experiment carries
about 0.012 nats of extra uncertainty. If H1 fails, the first result is recorded as not replicated and
the only consequence of load is on wall-clock bounds and latencies.

## Envelope

| quantity | bound |
|---|---|
| runs | 2 conditions x 2 seeds x 6 repeats = 24, 16,384,000 bytes each |
| order | quiet first when seed + repeat is even, loaded first otherwise: 6 pairs of each order, asserted |
| load | 8 processes of 256 x 256 matrix products, started for one run and terminated after it |
| wall clock | 180 s per run and 2,400 s for the script, both enforced; 448 s measured for 12 runs |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 24 runs in 897 s, with no other job on the machine.

| pairs | loaded minus quiet, mean and standard error | negative |
|---|---|---|
| all 12 | +0.0026 +/- 0.0020 | 4 |
| 6 with the quiet run first | +0.0029 +/- 0.0039 | 2 |
| 6 with the loaded run first | +0.0022 +/- 0.0015 | 2 |

- **H1 failed.** The shift does not replicate: +0.0026 nats over 12 pairs, 1.3 standard errors from zero and
  of the opposite sign. The six pairs run in the order of the first test give +0.0029, so the first result
  was not an effect of order either: it was six pairs.
- **H2 held.** Second minus first of a pair is +0.0004 +/- 0.0021.
- **H3 held.** Loaded runs are 14.6 % slower.

Taken with the first test, 18 pairs average -0.0024 nats. CPU load of this kind does not move the loss by
0.006 nats; it slows the run by 15 %.

What the 36 runs of the two tests do show is the spread of equal-seed repeats: quiet runs of seed 1 range
from 1.5453 to 1.5615 and of seed 2 from 1.5388 to 1.5645, that is 0.016 and 0.026 nats, against 0.012 in
`core-repeat-spread-tuned`. The standard deviation of a repeat is about 0.006 to 0.008. The two values of
`opt-adamw-grid-extension` that started this, 0.003 and 0.008 above four later repeats, are inside that
spread: four repeats gave too narrow a range, and there was nothing to explain.

## Does not show

- Any other kind of load: another process on the GPU, memory pressure, thermal throttling.
- A mechanism, whatever the outcome: nothing inside the training step is recorded.
- The effect at another model size, corpus or step count.
- An effect smaller than about 0.006 nats: 12 pairs whose differences spread by about 0.01 do not resolve it.

## Verification

```
$ uv run llmlab run experiments/core-load-order-replication
$ uv run python experiments/core-load-order-replication/report.py
```
