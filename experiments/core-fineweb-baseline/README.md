# core-fineweb-baseline

Everything before this ran on 1 MB of Shakespeare. This is the first run on the lab's larger corpus: the
first 100 MB of whole documents of one pinned file of FineWeb (`HuggingFaceFW/fineweb`, sample-10BT), read
through the hub source added to the core, with 1 % held out. It also is the first run that compares arms
with different context lengths, which the fixed evaluation regions now allow: every arm is scored on the
same 262,144 validation bytes.

Three arms, 3 seeds each, 0.85M parameters, 16,384,000 training bytes per run:

- `ctx256`: the tuned baseline of `opt-adamw-weak-baseline` (learning rate 6e-3, weight decay 0.3).
- `lr0.001-wd0.1`: the lab's original default, to see whether the tuning transfers to another corpus.
- `ctx128`: context 128 and batch 128, so the same bytes per step, scored on the same regions.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (the chain works).** Every run beats the unigram baseline of its corpus. Prediction: unigram
  between 3.1 and 3.4 nats per byte; `ctx256` between 1.75 and 2.10, above the 1.55 measured on Shakespeare
  because web text is less regular and the model cannot memorise 99 MB.
- **H2 (the tuning transfers).** `ctx256` beats `lr0.001-wd0.1` by more than 0.023 nats. Prediction: a gain
  between 0.10 and 0.30, against 0.28 on Shakespeare.
- **H3 (context matters, measurably).** `ctx128` is worse than `ctx256` by more than 0.023 nats.
  Prediction: between 0.02 and 0.08.
- **H4 (less noise).** The standard deviation over the 3 seeds of `ctx256` is below the 0.014 measured on
  Shakespeare, because the validation regions no longer overlap and nothing is memorised. Prediction:
  between 0.003 and 0.010.
- **H5 (same speed).** Steady throughput of `ctx256` is within 3 % of the 487,000 bytes per second measured
  on Shakespeare: the corpus size does not enter a training step.

## Envelope

| quantity | bound |
|---|---|
| corpus | 99,995,199 bytes, 31,958 documents, checksum pinned; 3.5 s to materialise when measured |
| runs | 3 arms x 3 seeds = 9, 16,384,000 bytes each |
| memory | about 0.8 GB for the corpus as 64-bit token ids, plus the model |
| wall clock | 180 s per run, enforced; 34.3 s per run measured on Shakespeare, so about 5 min |
| tier | 0, cost 0 USD |

## Result

Run on 2026-12-20: 9 runs, 28 to 35 s each. The corpus was materialised from the hub by the run itself.

| arm | seeds 1, 2, 3 (nats per byte) | mean | stdev | bytes per second |
|---|---|---|---|---|
| `ctx256` | 1.6193, 1.6258, 1.6225 | 1.6226 | 0.0033 | 484,779 |
| `ctx128` | 1.5992, 1.6152, 1.6108 | 1.6084 | 0.0083 | 588,951 |
| `lr0.001-wd0.1` | 2.0141, 2.0390, 2.0223 | 2.0251 | 0.0127 | 480,683 |

- **H1 held, with the number wrong.** Every run beats the unigram baseline (3.2619 nats, inside the
  predicted range). But `ctx256` reaches 1.6226, below the predicted 1.75 to 2.10: at this budget web text
  is only 0.07 nats harder than Shakespeare, not 0.2 to 0.5.
- **H2 held.** The tuned setting beats the original default by 0.403 nats, more than the predicted 0.10 to
  0.30 and more than the 0.28 measured on Shakespeare.
- **H3 failed.** Context 128 is 0.014 nats better than context 256, not worse, and the difference is below
  the 0.023 threshold. It is also 21 % faster at equal bytes per step.
- **H4 held.** The seed standard deviation of `ctx256` is 0.0033, against 0.014 on Shakespeare.
- **H5 held.** Throughput is 0.5 % below the Shakespeare figure.

Reading: the hub source, the 100 MB corpus and the fixed evaluation regions work end to end at unchanged
speed. Runs on this corpus are about four times less noisy across seeds, so smaller effects become
readable, but the 0.023 threshold was measured on Shakespeare and a threshold for this corpus needs its own
noise-floor run. At 16M training bytes a 0.85M-parameter model gets nothing readable from the second half
of a 256-byte context; whether that holds with more training is not shown.


## Does not show

- A tuned optimum on this corpus: only two settings are compared.
- Anything about models that could use 100 MB: 0.85M parameters see 16 % of the corpus once.
- A noise threshold for this corpus beyond 3 seeds of one arm.
- Quality of the corpus itself; the documents are taken in file order, not sampled.

## Verification

```
$ uv run llmlab run experiments/core-fineweb-baseline
$ uv run python experiments/core-fineweb-baseline/report.py
```
