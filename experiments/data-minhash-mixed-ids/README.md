# data-minhash-mixed-ids

`data-minhash-lsh-parity` showed that the lab's MinHash is badly biased on consecutive integer ids. Does
passing ids through `mix_ids` (a 64-bit avalanche mixer, `src/llmlab/data/minhash.py`) remove the bias?
Same sets, same seeds, same hash families as that experiment; the only change is the mixing step.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1.** On consecutive ids, every flag rate is within 0.03 of `1 - (1 - s^8)^14`, against gaps of 0.12 to
  0.33 without mixing.
- **H2.** On consecutive ids, the estimate's bias is below 0.005 in absolute value and its RMSE within 10 %
  of `sqrt(s (1 - s) / 112)`, against a bias of -0.07 to -0.08 and a ratio of 2.1 to 2.4 without mixing.
- **H3.** The random layout still meets both thresholds: mixing does not degrade the case that already worked.

## Envelope

| quantity | bound |
|---|---|
| work | 2 layouts x 4 similarity levels x 5,000 pairs, sets of 170 to 185 elements, 112 hashes |
| wall clock | 300 s, enforced; about 3 s expected from the parity run; CPU only |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20, 3.0 s of 300 s.

| layout | s | flag rate | closed form | abs. error | estimate bias | RMSE | closed form | ratio |
|---|---|---|---|---|---|---|---|---|
| random | 0.70 | 0.5608 | 0.5645 | 0.0037 | +0.0003 | 0.0441 | 0.0433 | 1.019 |
| random | 0.75 | 0.7700 | 0.7716 | 0.0016 | -0.0001 | 0.0411 | 0.0409 | 1.003 |
| random | 0.80 | 0.9226 | 0.9235 | 0.0009 | +0.0002 | 0.0374 | 0.0378 | 0.991 |
| random | 0.85 | 0.9884 | 0.9884 | 0.0000 | -0.0008 | 0.0340 | 0.0337 | 1.006 |
| consecutive | 0.70 | 0.5648 | 0.5645 | 0.0003 | -0.0003 | 0.0431 | 0.0433 | 0.995 |
| consecutive | 0.75 | 0.7618 | 0.7716 | 0.0098 | -0.0005 | 0.0406 | 0.0409 | 0.993 |
| consecutive | 0.80 | 0.9258 | 0.9235 | 0.0023 | -0.0001 | 0.0380 | 0.0378 | 1.005 |
| consecutive | 0.85 | 0.9886 | 0.9884 | 0.0002 | +0.0010 | 0.0337 | 0.0337 | 0.999 |

- **H1 held**: the largest gap on consecutive ids is 0.0098 (bound 0.03), down from 0.33.
- **H2 held**: the largest bias on consecutive ids is 0.0010 in absolute value (bound 0.005), down from
  0.08; the RMSE ratio is between 0.993 and 1.005 (bound 10 %), down from 2.1 to 2.4.
- **H3 held**: the random layout stays within both thresholds (largest gap 0.0037, ratio 0.991 to 1.019).
- With mixing, consecutive and random ids are indistinguishable at this sample size.

## Does not show

- That mixing is sufficient for every structure: only consecutive integers are tested. Shingle ids of real
  text have another structure.
- That the mixer is a good hash in general: it is tested for one property, on one layout.
- Anything at corpus scale, or any effect on a trained model.

## Verification

```
$ uv run llmlab run experiments/data-minhash-mixed-ids
$ uv run python experiments/data-minhash-mixed-ids/report.py
$ uv run pytest tests/test_data_minhash.py
```
