# core-throughput-ladder

Measures training throughput and accelerator memory at four model sizes, so that envelopes stop being
extrapolated from the single 0.85M-parameter smoke run. Backlog entry: `research/axes/08-open-ecosystem/`.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog).** Steady tokens per second times parameter count stays within a factor of 2 across the
  4.9M, 25M and 85M models.
- **H2 (backlog).** The 0.85M model falls short of that line by more than 2x: its product is less than half
  the smallest product of the three larger models, because fixed per-step overhead dominates.
- **Prediction.** Steady throughput of 150k–300k tokens/s at 4.9M, 40k–100k at 25M, 12k–35k at 85M.

## Envelope

| quantity | bound |
|---|---|
| models | 854,272 · 4,856,320 · 25,445,376 · 85,366,272 parameters, context 256, batch 64, float32 |
| tokens | 60 steps x 16,384 = 983,040 per model; steps 21–60 are timed as "steady" |
| wall clock | 900 s per model, enforced. A guess: no model above 0.85M had been timed |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20, Apple M5 Max, MPS, torch 2.11.0, float32, batch 64 x context 256.

| run | parameters | steady tokens/s | tokens/s x parameters | driver memory after the run |
|---|---|---|---|---|
| p0.85m-d128-l4 | 854,272 | 491,408 | 4.20e11 | 2.13 GiB |
| p4.9m-d256-l6 | 4,856,320 | 172,404 | 8.37e11 | 3.22 GiB |
| p25m-d512-l8 | 25,445,376 | 57,293 | 1.46e12 | 9.40 GiB |
| p85m-d768-l12 | 85,366,272 | 17,883 | 1.53e12 | 15.78 GiB |

- **H1 held**: the product spreads by 1.82x over the three larger models (bound 2x).
- **H2 failed, narrowly**: the smallest larger-model product is 1.99x the 0.85M product, not more than 2x.
- **The predicted ranges held**: 172k, 57k and 18k tokens/s.
- What the table actually says is not "constant above 4.9M": the product keeps rising up to 25M and is flat
  only between 25M and 85M (1.46e12 against 1.53e12). The usable rule on this machine is
  `tokens/s ~ 1.5e12 / parameters` from 25M parameters up; below that, per-step overhead makes a model
  slower than the rule says (2x at 4.9M, 3.6x at 0.85M).
- Budget consequences at these settings: 620M tokens per hour at 4.9M parameters, 206M at 25M, 64M at 85M.
  One billion tokens through the 85M model is 15.5 hours.
- Whole-run wall clock: 2.3 s, 6.1 s, 18.2 s and 55.4 s, against an envelope of 900 s each.

A test run of about one second of CPU was started on the same machine during the 85M run; the steady
window is about 37 s, so the effect on that row is within a few percent at most.

## Does not show

- Nothing about loss: 60 steps train nothing useful.
- One context length, one batch size, float32 only; no mixed precision, no `torch.compile`, no MLX.
- `accelerator_allocated_bytes` is what the Metal driver holds after the run, caches included. It is an upper
  bound on what the model needed, not a peak measurement.
- 40 timed steps, one execution per size: no variance estimate.

## Verification

```
$ uv run llmlab run experiments/core-throughput-ladder
$ uv run python experiments/core-throughput-ladder/report.py
```
