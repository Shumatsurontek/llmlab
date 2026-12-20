# arch-rope-vs-learned

First architecture experiment, run with the instrument calibrated by `core-noise-floor` and the baseline
tuned by `opt-adamw-weak-baseline`: replace the learned position table by rotary embeddings
[@su2021roformer] and change nothing else. A reduced form of the backlog's `arch-position-extrapolation`
(`research/axes/03-architectures/`), which also asks for sinusoidal positions, ALiBi and 1,024-byte windows.

The rotary code is local (`rope.py`). Before training, the run executes five closed-form checks on CPU and
fails if one does not hold: rotation equals complex multiplication, norms are preserved, attention scores
depend only on relative position, the model is causal and translation-invariant, and shared weights start
equal to the baseline's at equal seed.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1.** At equal steps and equal seeds, the rotary model's 3-seed mean validation loss is lower than the
  learned-position model's by at least 0.023 nats per byte, the smallest difference of 3-seed means that
  `core-noise-floor` allows to read. Prediction: a gain of 0.03 to 0.10 nats.
- **H2 (backlog).** Evaluated on 512-byte windows, twice the trained length, the rotary model's loss on
  positions 256 to 511 is more than 0.10 bits per byte (0.069 nats) above its loss on positions 128 to 255
  of trained-length windows. The learned-position model cannot be evaluated past 256 at all.
- **H3.** The rotation costs less than 15 % of steady throughput.

## Envelope

| quantity | bound |
|---|---|
| runs | 2 arms x 3 seeds (1, 2, 3), 1,000 steps x 64 x 256 = 16,384,000 tokens each |
| parameters | 854,272 learned; 821,504 rotary (no position table: 32,768 fewer) |
| wall clock | 180 s per run and 900 s for the whole script, both enforced; about 35 s per run expected from the 854,272-parameter row of `docs/COMPUTE.md` |
| optimizer | AdamW, learning rate 6e-3, weight decay 0.3: the best cell of `opt-adamw-weak-baseline`. The learned arm repeats that cell (1.552, 1.538, 1.562 nats for seeds 1 to 3), which checks this script against the core runner |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20, 232 s of 900 s; the five closed-form checks passed before training. A first
launch stopped after its first training run on a float64 conversion that MPS does not support, in the
per-position evaluation of `run.py`; it wrote no result and showed no metric. The line was fixed and the
experiment relaunched.

| arm | seed 1 | seed 2 | seed 3 | mean (nats per byte) | steady tokens/s |
|---|---|---|---|---|---|
| learned positions | 1.5484 | 1.5371 | 1.5667 | 1.5507 | 485,692 |
| rotary | 1.5039 | 1.5081 | 1.4925 | 1.5015 | 406,102 |

| rotary model, mean of 3 seeds | loss (nats per byte) |
|---|---|
| trained length 256, positions 128 to 255 | 1.487 |
| length 512, positions 0 to 255 | 1.500 |
| length 512, positions 256 to 511 | 2.382 |

- **H1 held**: the rotary model is 0.049 nats below the learned-position model (threshold 0.023), inside
  the predicted 0.03 to 0.10. Every seed agrees (+0.044, +0.029, +0.074), with 4 % fewer parameters.
- **H2 held, massively**: past the trained length the loss rises by 1.29 bits per byte (threshold 0.10).
  Positions 0 to 255 of the same windows are unaffected (1.500 against 1.502 at trained length), so the
  damage is confined to positions the model never saw. Rotary embeddings as implemented here do not
  extrapolate at all at this scale.
- **H3 failed**: the rotation costs 16.4 % of steady throughput (bound 15 %). The angles are recomputed at
  every forward pass in every layer; caching them is the obvious fix and has not been tried.
- **Cross-check of the script against the core runner**: the learned arm's mean, 1.5507, equals the mean
  of the same cell in `opt-adamw-weak-baseline` (1.5507); per-seed differences are at most 0.004 nats, the
  size of the same-seed spread on MPS.
- The gain survives the throughput cost: at step 750, after 31 s, the rotary model is at 1.523 (mean of 3
  seeds), already below the learned model's final 1.551 after 35 s. This reads an intermediate evaluation
  of a 1,000-step schedule; a run scheduled for equal time was not made.

## Does not show

- Anything beyond 0.85M parameters, 16M tokens and a 1 MB corpus. Both models are still improving at the
  last step, so a gain here may be faster convergence, not a better end point.
- A comparison at equal parameters: the learned model has 4 % more.
- Extrapolation in general: one test length, twice the trained one, and no ALiBi or sinusoidal arm.
- That the rotary base (10,000) or the learning rate suits both arms equally: the baseline's learning rate
  was tuned for learned positions only.

## Verification

```
$ uv run llmlab run experiments/arch-rope-vs-learned
$ uv run python experiments/arch-rope-vs-learned/report.py
```
