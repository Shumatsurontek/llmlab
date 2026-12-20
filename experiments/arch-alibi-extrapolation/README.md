# arch-alibi-extrapolation

`arch-rope-vs-learned` showed that rotary positions do not extrapolate at all here. This experiment adds the
arm the backlog's `arch-position-extrapolation` (`research/axes/03-architectures/`) is really about:
attention with linear biases [@press2021train], trained on 256-byte windows and scored on 512 and 1,024.

The code is local (`alibi.py`). Its definition was read from the paper's text, not recalled: bias
`-m (i - j)` added before the softmax, slopes `2^(-8h/n)`, fixed, no position embedding. Before training,
the run executes six closed-form checks on CPU, among them the slope values the paper prints for 8 and 16
heads and equality with the lab's reference attention when the bias is zero.

Same model size, data, seeds, optimizer setting and budget as `arch-rope-vs-learned`, whose recorded arms
are the comparison. That experiment's learned arm reproduced the core runner within 0.004 nats per seed.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog).** On 1,024-byte windows, four times the trained length, the ALiBi model's validation loss
  is at most 0.02 bits per byte above its own loss on 256-byte windows. Prediction: between -0.05 and +0.02,
  since longer windows also give more context.
- **H2.** At the trained length, ALiBi beats learned positions by at least 0.023 nats, the noise threshold
  for 3-seed means: a mean below 1.5277 against the recorded 1.5507. Prediction: 1.49 to 1.53.
- **H3.** The bias costs less than 15 % of steady throughput against the recorded learned arm
  (485,692 tokens/s).

## Envelope

| quantity | bound |
|---|---|
| runs | 1 arm x 3 seeds (1, 2, 3), 1,000 steps x 64 x 256 = 16,384,000 tokens each |
| parameters | 821,504 (no position table) |
| evaluation | 1,024 windows of 256; 512 windows of 512; 256 windows of 1,024, so the same number of bytes each |
| wall clock | 180 s per run and 900 s for the script, both enforced; 35 to 41 s per run in `arch-rope-vs-learned` |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 3 runs, 116 s in total. All six closed-form checks passed before training.

| seed | loss at 256 (nats) | at 512, all positions | at 1,024, all positions | at 1,024, positions past 256 | tokens/s |
|---|---|---|---|---|---|
| 1 | 1.5445 | 1.5312 | 1.5318 | 1.5279 | 452,712 |
| 2 | 1.5445 | 1.5329 | 1.5334 | 1.5308 | 451,602 |
| 3 | 1.5523 | 1.5403 | 1.5388 | 1.5369 | 449,257 |
| mean | 1.5471 | 1.5348 | 1.5347 | 1.5319 | 451,190 |

- **H1 held.** On 1,024-byte windows the loss is 0.018 bits per byte below the loss on 256-byte windows,
  inside the predicted -0.05 to +0.02. Positions never seen in training are not worse than seen ones
  (1.5319 against 1.5430 nats). The rotary model lost 1.29 bits per byte in the same situation.
- **H2 failed.** ALiBi is 0.0036 nats better than the recorded learned arm (1.5507), and 0.0053 better than
  the mean over seeds of all 17 recorded runs of that baseline (1.5524): both far below the 0.023 threshold. It is
  0.046 nats worse than rotary positions (1.5015), which is readable.
- **H3 held.** Throughput is 7.1 % below the recorded learned arm; rotary cost 16.4 %.

Reading: at this size, rotary positions buy loss at the trained length and cannot be used past it; ALiBi
buys nothing at the trained length and keeps working at four times that length. The longer context
itself is worth little here (0.012 nats from 256 to 1,024 bytes), so this run cannot tell extrapolation
from a model that mostly looks at recent bytes, as the backlog entry warned. The backlog's sinusoidal arm
was not run.

## Does not show

- Anything beyond 0.85M parameters, 16M tokens and a 1 MB corpus.
- A same-run comparison: the learned and rotary numbers are read from another experiment's results, run
  the same day on the same code path; repeats of that baseline at equal seed differ by up to 0.012 nats (`core-repeat-spread-tuned`).
- Longer windows are scored on fewer, differently placed windows than the trained length, so part of any
  difference is the evaluation set.
- That extrapolation continues past four times the trained length.

## Verification

```
$ uv run llmlab run experiments/arch-alibi-extrapolation
$ uv run python experiments/arch-alibi-extrapolation/report.py
```
