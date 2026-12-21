# arch-sinusoidal-extrapolation

Last arm of the backlog's `arch-position-extrapolation` (`research/axes/03-architectures/`): fixed
sinusoidal positions [@vaswani2017attention], trained on 256-byte windows and scored on 512 and 1,024.
`arch-rope-vs-learned` showed rotary positions lose 1.29 bits per byte past the trained length;
`arch-alibi-extrapolation` showed ALiBi loses nothing.

The code is local (`sinusoidal.py`): the table is the paper's formula, checked against values computed by
hand before training. One choice is not in the formula. The lab's token embeddings start at standard
deviation 0.02, the table has root mean square 0.707, and the paper's models scaled their embeddings up
instead. Two arms cover it: `unit` adds the table as written, `matched` multiplies it by 0.0283 so that its
root mean square is 0.02, the size of the learned table it replaces.

Same model, data, seeds, optimizer setting and budget as the two earlier position experiments; their
recorded arms are the comparison.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog).** On 1,024-byte windows the loss of each arm is more than 0.10 bits per byte above its
  own loss on 256-byte windows. Prediction: between 0.2 and 2.0 for both.
- **H2.** At the trained length, `matched` is within 0.023 nats of learned positions (1.5524, the mean
  over seeds of all 17 recorded runs). Prediction: between 1.53 and 1.58.
- **H3.** `unit` is worse than `matched` by more than 0.023 nats at the trained length: a position signal
  35 times larger than the token signal at initialisation. Prediction: between 1.57 and 1.70.
- **H4.** Throughput of both arms is within 5 % of the recorded learned arm (485,692 bytes per second).

## Envelope

| quantity | bound |
|---|---|
| runs | 2 arms x 3 seeds (1, 2, 3), 1,000 steps x 64 x 256 = 16,384,000 bytes each |
| parameters | 821,504 (no position table) |
| evaluation | 1,024 windows of 256; 512 windows of 512; 256 windows of 1,024 |
| wall clock | 180 s per run and 900 s for the script, both enforced; about 37 s per run expected |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 6 runs. All six closed-form checks passed for both scales before training.

| arm | seeds 1, 2, 3 at 256 (nats) | mean | at 512 | at 1,024 | 1,024 against 256 (bits per byte) |
|---|---|---|---|---|---|
| `matched` | 1.6386, 1.6437, 1.6593 | 1.6472 | 2.6635 | 3.2281 | +2.28 |
| `unit` | 2.1868, 2.0829, 2.5270 | 2.2655 | 3.5710 | 4.3216 | +2.97 |

Recorded at the trained length: learned 1.5524, ALiBi 1.5471, rotary 1.5015.

- **H1 held, beyond the predicted range.** Both arms lose more than 0.10 bits per byte on 1,024-byte
  windows: 2.28 and 2.97, above the 2.0 that was the top of the prediction. Positions past 256 are scored
  at 3.76 and 5.01 nats, worse than the unigram baseline of the corpus (3.35).
- **H2 failed.** `matched` is 0.095 nats worse than learned positions, four times the threshold.
- **H3 held, far beyond the prediction.** `unit` is 0.618 nats worse than `matched` and its seeds spread
  over 0.44 nats; the prediction was 1.57 to 1.70 and the measure is 2.27.
- **H4 held.** Throughput is 0.8 % and 0.7 % below the recorded learned arm.

Reading: with the three position experiments together, at 0.85M parameters and 16M bytes: rotary is the
best at the trained length (1.50), learned and ALiBi are equal within noise (1.55), sinusoidal is worst
(1.65 at its better scale); only ALiBi survives longer windows. The sinusoidal table added as written
swamps embeddings that start at 0.02, so the scale is a hyperparameter of this component, not a detail.
Only two scales were tried: a third could do better than `matched`.


## Does not show

- Anything beyond 0.85M parameters, 16M bytes and a 1 MB corpus.
- A same-run comparison: the learned, rotary and ALiBi numbers are read from earlier experiments, and
  repeats of the learned baseline at equal seed differ by up to 0.012 nats (`core-repeat-spread-tuned`).
- The paper's own setting, where embeddings are multiplied by the square root of the width.
- Longer windows are scored on fewer, differently placed windows than the trained length.

## Verification

```
$ uv run llmlab run experiments/arch-sinusoidal-extrapolation
$ uv run python experiments/arch-sinusoidal-extrapolation/report.py
```
