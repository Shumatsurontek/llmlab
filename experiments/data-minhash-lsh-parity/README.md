# data-minhash-lsh-parity

Does the lab's from-scratch MinHash-LSH (`src/llmlab/data/minhash.py`) follow the closed forms it is supposed
to follow? Backlog entry: `research/axes/01-pretraining-data/`. This is the parity experiment every later
deduplication experiment depends on.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog).** With 112 hashes in 14 bands of 8, pairs of random sets built with exact Jaccard
  similarity 0.70, 0.75, 0.80 and 0.85 are flagged at rates within 0.03 of `1 - (1 - s^8)^14`
  (0.565, 0.772, 0.924, 0.988), over 5,000 pairs per level.
- **H2 (backlog).** The 112-hash estimate of the similarity has a root-mean-square error within 10 % of
  `sqrt(s (1 - s) / 112)` (0.0433, 0.0409, 0.0378, 0.0337).
- **H3 (added, stress case).** The hash family is `(a x + b) mod p`: 2-universal, not min-wise independent.
  On sets of *consecutive* integers whose intersection is the middle of the interval, I expect the minimum
  to fall on the ends of the interval more often than a uniform choice would, so the estimate is biased
  low by more than 0.01 and at least one flag rate misses the closed form by more than 0.03.

## Envelope

| quantity | bound |
|---|---|
| work | 2 layouts x 4 similarity levels x 5,000 pairs, sets of 170 to 185 elements, 112 hashes |
| hash families | a fresh one every 500 pairs, so 10 per level |
| memory | under 1 GB: 500 pairs x 185 elements x 112 hashes x 8 bytes per temporary |
| wall clock | 300 s, enforced; CPU only, no accelerator slot |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20, 2.9 s of 300 s.

| layout | s | flag rate | closed form | abs. error | estimate bias | RMSE | closed form | ratio |
|---|---|---|---|---|---|---|---|---|
| random | 0.70 | 0.5586 | 0.5645 | 0.0059 | -0.0007 | 0.0430 | 0.0433 | 0.994 |
| random | 0.75 | 0.7894 | 0.7716 | 0.0178 | -0.0004 | 0.0405 | 0.0409 | 0.989 |
| random | 0.80 | 0.9206 | 0.9235 | 0.0029 | -0.0001 | 0.0375 | 0.0378 | 0.991 |
| random | 0.85 | 0.9878 | 0.9884 | 0.0006 | +0.0001 | 0.0335 | 0.0337 | 0.992 |
| consecutive | 0.70 | 0.2416 | 0.5645 | 0.3229 | -0.0819 | 0.0930 | 0.0433 | 2.147 |
| consecutive | 0.75 | 0.4416 | 0.7716 | 0.3300 | -0.0772 | 0.0884 | 0.0409 | 2.160 |
| consecutive | 0.80 | 0.6802 | 0.9235 | 0.2433 | -0.0687 | 0.0795 | 0.0378 | 2.104 |
| consecutive | 0.85 | 0.8660 | 0.9884 | 0.1224 | -0.0716 | 0.0816 | 0.0337 | 2.418 |

- **H1 held** on random sets: the largest gap is 0.0178 (bound 0.03). That gap is 3.0 binomial standard
  errors; the 500 pairs of a hash family share their 112 hashes, so they are not independent and the
  binomial standard error understates the real one.
- **H2 held**: the RMSE is within 1.1 % of the binomial prediction at every level (bound 10 %).
- **H3 held, and by far more than predicted**: on consecutive integers the estimate is biased low by 0.07 to
  0.08, its RMSE is 2.1 to 2.4 times the prediction, and the flag rate at s = 0.70 is 0.24 instead of 0.56.
  A near-duplicate detector built on this hash family misses more than half of the pairs it should flag
  when element ids are structured.
- Consequence taken in the lab: ids are passed through a mixing function before the linear family; the
  check is `experiments/data-minhash-mixed-ids/`.

## Does not show

- Throughput or memory at corpus scale: nothing here indexes, buckets or shuffles documents.
- Real documents: shingle sets of text are neither uniform random sets nor intervals.
- Whether removing flagged documents helps a model; that is `data-dedup-fixed-budget`.
- Agreement with `datasketch`, which the backlog entry also asks for: the package is not a dependency of
  the lab, and adding one is the owner's decision. The parity here is against closed forms and against a
  pure-Python reference in `tests/test_data_minhash.py`.

## Verification

```
$ uv run llmlab run experiments/data-minhash-lsh-parity
$ uv run python experiments/data-minhash-lsh-parity/report.py
$ uv run pytest tests/test_data_minhash.py
```
