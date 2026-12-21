# core-load-sensitivity

`core-repeat-spread-tuned` left one thing unexplained: with identical code and configuration, two values of
`opt-adamw-grid-extension` fell 0.003 and 0.008 nats above four repeats made later. The only difference
noticed was that other jobs were using the machine during those runs. This experiment tests that lead:
the same cell (learning rate 6e-3, weight decay 0.3, seeds 1 and 2) is run 3 times quiet and 3 times while
8 other processes multiply matrices on the CPU, the two conditions alternating run by run so that drift
over time cannot pass for an effect of load.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (the lead).** Load moves the result: for at least one seed, the mean of the 3 loaded runs differs
  from the mean of the 3 quiet runs by more than 0.006 nats, the widest range of quiet repeats seen so far.
  Prediction: this fails. A training step's arithmetic runs on the GPU and nothing in it reads the CPU's
  state; I expect a difference below 0.004 for both seeds.
- **H2 (the load is real).** Loaded runs train at least 5 % slower than quiet ones. Prediction: 5 to 40 %.
- **H3 (repeats agree with the record).** The quiet runs fall inside the range of all recorded runs of
  their seed: 1.5475 to 1.5567 for seed 1, 1.5367 to 1.5485 for seed 2.

## Envelope

| quantity | bound |
|---|---|
| runs | 2 conditions x 2 seeds x 3 repeats = 12, 16,384,000 bytes each |
| load | 8 processes of 256 x 256 matrix products, started for one run and terminated after it |
| wall clock | 180 s per run and 1,500 s for the script, both enforced; 34 s per run quiet |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 12 runs in 448 s, with no other job on the machine.

| seed | quiet | loaded | loaded minus quiet | slowdown |
|---|---|---|---|---|
| 1 | 1.5597, 1.5534, 1.5615; mean 1.5582 | 1.5559, 1.5451, 1.5516; mean 1.5509 | -0.0074 | 14.5 % |
| 2 | 1.5645, 1.5561, 1.5388; mean 1.5532 | 1.5364, 1.5365, 1.5346; mean 1.5358 | -0.0173 | 16.1 % |

- **H1 held, against my prediction.** Both seeds shift by more than 0.006 nats, in the same direction: the
  loaded runs end lower. Each of the 6 loaded runs is below the quiet run made just before it (differences
  -0.0038 to -0.0281, mean -0.0123, about 3.1 standard errors of that mean).
- **H2 held.** Loaded runs are 14.5 % and 16.1 % slower.
- **H3 failed.** 4 of the 6 quiet runs are above the recorded range of their seed, and the quiet repeats of
  seed 2 span 0.0257 nats, twice the widest range recorded before. The 0.006 threshold of H1 was built on
  a range this run shows to be too narrow.

What this does and does not establish. Six pairs with one sign have a two-sided sign-test probability of
0.03: suggestive, not settled. No mechanism is known: the CPU smoke gave identical losses with and without
load, and nothing in the training step reads the clock or the CPU's state. And the design has a flaw I
did not see when writing it: the loaded run of a pair always comes right after the quiet one, so "under
load" and "second of the pair" cannot be told apart. `core-load-order-replication` repeats the test with
the order alternating.

**Not replicated.** Over 12 pairs with alternating order the shift is +0.0026 +/- 0.0020 nats, and +0.0029
over the six pairs run in this experiment's order. H1 held here by its letter and is not a finding.

## Does not show

- Any other kind of load: another process on the GPU, memory pressure, thermal throttling.
- That load never matters: 3 repeats per cell detect a shift of about 0.006 nats, not less.
- What made the two values of `opt-adamw-grid-extension` differ, if H1 fails.

## Verification

```
$ uv run llmlab run experiments/core-load-sensitivity
$ uv run python experiments/core-load-sensitivity/report.py
```
