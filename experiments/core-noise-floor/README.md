# core-noise-floor

How much two runs of the smoke configuration differ when nothing changes, and when only the seed changes.
Every later comparison at this scale is read against these two numbers.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1.** Three runs with the same seed on MPS differ by at most 0.005 nats per byte in final validation
  loss (max minus min). Three earlier executions of the smoke run spread by 0.003.
- **H2.** Across five different seeds, the standard deviation of final validation loss is between 0.003 and
  0.02 nats per byte.
- **Consequence to compute.** With seed standard deviation s, two single runs must differ by about 2.8 s
  (two standard errors of a difference) before the difference means anything.

## Envelope

| quantity | bound |
|---|---|
| runs | 8, each the smoke configuration: 854,272 parameters, 16,384,000 tokens |
| wall clock | 180 s per run, enforced; about 35 s expected from the smoke run |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20, 8 runs of about 35 s each. Final validation loss in nats per byte:

| run | loss | | run | loss |
|---|---|---|---|---|
| same-seed-a | 1.8117 | | seed-1 | 1.8532 |
| same-seed-b | 1.8110 | | seed-2 | 1.8227 |
| same-seed-c | 1.8088 | | seed-3 | 1.8173 |
| | | | seed-4 | 1.8351 |
| | | | seed-5 | 1.8262 |

- **H1 held**: same seed, spread 0.0029 nats (bound 0.005). MPS is not bit-reproducible, but that noise is
  five times smaller than the seed noise.
- **H2 held**: across seeds, standard deviation 0.0140 nats (0.0202 bits per byte), mean 1.8309.
- **The numbers every comparison at this scale must use**, as two standard errors of a difference:

  | compared | smallest difference that means something |
  |---|---|
  | two single runs | 0.040 nats, 0.057 bits per byte |
  | two 3-seed means | 0.023 nats, 0.033 bits per byte |
  | two n-seed means | 0.040 / sqrt(n) nats |

- Consequence for the backlogs: a hypothesis with a threshold of 0.01 bits per byte, such as
  `arch-kv-sharing-cache`, needs about 33 seeds per arm at this configuration to be decided. Such
  thresholds must be raised, the runs lengthened, or the seeds multiplied; three seeds do not decide them.
- The floor was measured at learning rate 1e-3. `opt-adamw-weak-baseline` later showed that this rate is
  far from the optimum and that the seed spread is smaller near it (0.004 to 0.012 against 0.014 to 0.021),
  so these thresholds are conservative for a tuned configuration.
- Provenance: `fingerprints.core` in `results.json` describes the tree at the end of the run. During the
  run, `src/llmlab/data/minhash.py`, which training does not import, was edited; the code that trained is
  the tree before that edit. The runner has since been changed to fingerprint at the start of a run.
- The seed with the worst final loss (seed-1) was not the worst at step 250: the ranking of seeds changes
  during training, so an early evaluation does not predict the final one at this resolution.

## Does not show

- The noise floor of any other model size, token budget, dataset or optimizer setting.
- Five seeds give a rough standard deviation: its own uncertainty is about a third of its value.
- Seed changes both initialisation and batch order; the two are not separated.

## Verification

```
$ uv run llmlab run experiments/core-noise-floor
$ uv run python experiments/core-noise-floor/report.py
```
