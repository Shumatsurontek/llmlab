# scale-envelope-per-cell

`scripts/backlog-envelopes` flagged the scaling-law axis: its two grid experiments are listed at 49 hours
together and come out at up to 320 hours if every token went through the largest model of each grid. That
upper bound is not an estimate. This experiment computes the wall clock cell by cell: each cell of the
grids defined in `research/axes/05-scaling-laws/README.md` gets its own model size and token count
(`D = C / 6N`), timed with the throughput measured in `core-throughput-ladder`. Nothing is trained.

The survey sized the grids before the ladder existed, at 2.2e12 FLOP/s for every model at least as large as
the baseline and at the baseline's token rate below it.

## Hypothesis

Written before the computation, on 2026-12-20, from the ladder's four points read by eye.

- **H1.** `scale-isoflop-byte-grid` (25 cells, 2 extra seeds on the two smallest budgets, a 9-run
  learning-rate sweep, 10 % for evaluation) takes between 12 and 30 hours: below the survey's 38, because
  the ladder shows larger models running at two to four times the FLOP rate the survey assumed.
- **H2.** No single run of that grid takes more than 1.5 hours.
- **H3.** More than half of its cells need more training bytes than the 99,995,199 the pinned corpus holds,
  so the grid cannot be run single-epoch on it.

## Envelope

| quantity | bound |
|---|---|
| work | arithmetic on 8 model sizes, 5 budgets and 4 measured throughput points |
| wall clock | 60 s, enforced; under 1 s expected |
| tier | 0, cost 0 USD |

## Result

Computed on 2026-12-20. The ladder gives 2.5e12, 5.0e12, 8.8e12 and 9.2e12 FLOP/s at 0.85M, 4.9M, 25M and
85M parameters, against the 2.2e12 the survey assumed for all of them.

| experiment | runs | training tokens | hours, per cell, with 10 % evaluation | backlog hours | longest run |
|---|---|---|---|---|---|
| `scale-isoflop-byte-grid` | 50 | 1.67e10 | 18.2 | 38 | 2.08 h (2.76M parameters, 1.81e9 tokens) |
| `scale-noise-shifts-optimal-ratio` | 12 | 5.69e9 | 5.7 | 11 | 1.10 h |
| `scale-heldout-compute-extrapolation` | 2 | 1.37e9 | 7.4 | 28 | 3.57 h |
| `scale-metric-induced-emergence` | 7 | 7.00e8 | 1.7 | 5.5 | 0.71 h |

- **H1 held.** The IsoFLOP grid takes 18.2 hours, inside the predicted 12 to 30 and half the survey's 38.
- **H2 failed.** Two runs exceed 1.5 hours: 2.08 and 1.51 hours at 3e16 FLOPs for the 2.76M and 6.43M
  models, which sit between ladder points where the FLOP rate is still low. The slow cells are the small
  models at large budgets, not the large models.
- **H3 held.** 16 of the 28 rows need more bytes than the pinned corpus holds; the largest run needs
  1.95e9, twenty times the corpus.

One assumption was wrong and is not corrected in `results.json`, which is written once. The survey's own
token count for the learning-rate sweep (8.4e8) implies the sizes 0.85M, 2.76M and 6.43M; this run took
0.27M, 0.85M and 2.76M. With the survey's sizes the sweep costs 0.7 hours instead of 1.6, and the grid
17.2 hours instead of 18.2. No verdict changes.

Reading: the four scaling experiments cost about 33 hours of this machine, not the 82 the backlog lists
nor the 320 of the upper bound. Time is not what blocks month 3. The corpus is: single-epoch runs need up
to 2 GB of unique bytes, and the core holds a corpus as 64-bit token ids, 16 GB for 2 GB of text.


## Does not show

- Measured wall clock: rates between ladder points are interpolated on a log-log line, rates below the
  smallest measured model are capped at its rate, and the ladder was timed over 4 to 40 million tokens.
- Evaluation, tokenisation or data loading beyond a flat 10 %.
- Memory. The ladder recorded 15.8 GiB allocated for the 85M model at batch 64 x 256.
- Which three sizes the learning-rate sweep uses: the survey says 3 sizes at 1e15 FLOPs, the middle three
  of the kept cells are assumed.

## Verification

```
$ uv run llmlab run experiments/scale-envelope-per-cell
$ uv run python experiments/scale-envelope-per-cell/report.py
```
