# data-quality-filter-ablation

Two questions on a pool whose noise is known document by document. Does a filter find the noise (precision,
recall and F1 against the labels, on CPU, exact)? And does training on what the filter keeps recover the
held-out loss lost to the noise, at an equal budget of training bytes? Backlog entry
`data-quality-filter-ablation` of `research/axes/01-pretraining-data/`.

**The pool** is built by `run.py` from the lab's pinned FineWeb file, from one seed (`pool.py`). The 26,845
distinct documents of 100 to 2,000 words with at least 50 letter runs are permuted and cut into roles; a
source document has exactly one role.

| part | documents | made of | used for |
|---|---|---|---|
| `pilot` | 600 | 360 clean, 240 noise | choosing the heuristic thresholds, then excluded |
| validation | 1,000 | clean only, 2,707,901 bytes | held-out loss of every arm |
| `classifier_train` | 4,500 | 2,700 clean, 1,800 noise | fitting the classifier, nothing else |
| `lm` | 19,500 | 11,700 clean, 7,800 noise | scoring both filters, and every training arm |

Every part is 40 % noise by documents, one third per type. A noise document is generated from one real
source document that appears nowhere else (`noise.py`):

- `shuffled_words`: the words of the source in a random order, every whitespace run kept in place.
- `repeated_lines`: the source wrapped at 80 bytes, the first quarter of its distinct lines written 4 times
  each in a random order, so 75 % of its lines repeat an earlier line.
- `navigation`: menu-like lines, each 1 to 3 items joined by one of 5 separators, an item being 1 or 2
  consecutive capitalised words of the source, until the document is as long as its source.

Noise is 40.0 % of the `lm` part's bytes as well (53,157,973 bytes, of which 31,882,854 clean).

**The two filters** (`filters.py`), both scored on the `lm` part, the positive class being noise:

- `heuristic`: three line statistics in the family of FineWeb's custom line filters [@penedo2024fineweb]:
  share of lines that repeat an earlier line, share of lines under 30 bytes, share of non-whitespace bytes
  that are ASCII punctuation. A document is flagged when any statistic exceeds its threshold. The definitions
  are this experiment's, not datatrove's.
- `classifier`: a logistic regression on hashed word 1-gram and 2-gram frequencies (65,536 buckets,
  occurrences per 1,000 n-grams), the family of DataComp-LM's best filter [@li2024datacomp] but not fastText
  itself. It is fitted on `classifier_train` only; its L2 penalty is chosen among 5 values on a 20 %
  development share of `classifier_train`, then it is refitted on all of it. It flags at probability 0.5.
  It never sees a document of the part it is scored on, nor a source of one.
- `union` (scored, not trained on): flagged by either.

**How the thresholds were fixed.** Rule, stated before looking at any statistic: each threshold is the 99th
percentile of its statistic over the 360 clean documents of the pilot, rounded up to two decimals. No noise
label enters the rule. `pilot.py` prints the pilot statistics and the rule's output: 0.00 for the
duplicate-line share (fewer than 1 % of clean pilot documents repeat any line), 0.58 for the short-line
share, 0.08 for the symbol share. For comparison, FineWeb removes a document when the share of characters
in duplicated lines is at least 0.1, or when the share of lines shorter than 30 characters is at least 0.67
(section "Developing additional heuristic filters" of [@penedo2024fineweb]). On the pilot those thresholds
flag 8 of 360 clean documents, 2 of 80 shuffled, 80 of 80 repeated and 80 of 80 navigation documents. The
classifier's code was also exercised on the pilot alone (400 documents to fit, 200 to score): it flagged
every navigation document, about 7 % of the repeated ones and 25 to 50 % of the shuffled ones.

**The five arms**, 3 seeds each, same model, optimizer setting and budget, scored on the same held-out
clean text. Each arm's stream is its documents in a seeded shuffled order.

- `clean`: the `lm` documents labelled clean, what a perfect filter keeps. Upper reference.
- `noisy`: every `lm` document. Lower reference.
- `heuristic`, `classifier`: the `lm` documents the filter does not flag.
- `random`: a uniform sample of `noisy` with as many documents as the smaller of the two filtered pools.

**The metric** is the recovered share `r = (noisy - arm) / (noisy - clean)` of 3-seed mean losses
(`recovery.py`). It is a ratio of small differences, so:

- Its standard error is `sqrt(se_arm^2 + r^2 se_clean^2 + (1 - r)^2 se_noisy^2) / (noisy - clean)`. The
  standard error of an arm mean is its seed standard deviation over the square root of 3, the standard
  deviation being floored at the 0.0033 nats measured in `experiments/core-fineweb-baseline/` on the same
  model, corpus, optimizer setting and budget, because 3 seeds can show a spread near zero by chance.
- **Minimum gap: 0.027 nats.** A difference of two 3-seed means has a standard error of
  0.0033 x sqrt(2/3) = 0.0027 nats. At a gap of 0.027 nats a share of 0 or 1 has a standard error of 0.10,
  so the backlog's 0.80 and 0.20 sit 2 standard errors from a fully recovered and from an unrecovered arm.
  Below 0.027 nats no share is computed and H3a, H3b and H4 are recorded as undecided.
- A share claim is held or failed only if the share is at least 2 of its standard errors on that side of
  the threshold; otherwise it is undecided.

## Hypothesis

Written on 2026-12-20, before any filter was applied to a document outside the pilot and before any
training run. The predictions for the filters come from the pilot numbers above and from two arguments:
no line statistic changes when words are shuffled inside their whitespace, and a frequency vector does not
change when a text is written 4 times.

After these lines were written, the CPU part of `run.py` was executed once at full size to validate the
code (tiny model, 30 steps, CPU). It is deterministic, so the filter numbers of H1a, H1b and H1c were seen
by the author before the accelerator run; no threshold, prediction or parameter was changed afterwards.

- **H1a (backlog, heuristic).** The heuristic filter reaches F1 of at least 0.90 on the `lm` part.
  **Predicted to fail**: F1 0.78, between 0.74 and 0.82. Flagged share: repeated 1.00, navigation above
  0.98, shuffled between 0.01 and 0.06, clean between 0.01 and 0.05.
- **H1b (backlog, classifier).** The classifier reaches F1 of at least 0.90 on the `lm` part.
  **Predicted to fail**: F1 between 0.70 and 0.85. Flagged share: navigation above 0.98, shuffled between
  0.50 and 0.95, repeated below 0.30, clean below 0.05.
- **H1c (added).** The union of the two reaches F1 of at least 0.90. Prediction: 0.92, between 0.85 and
  0.97; it holds only if the classifier flags at least about 0.8 of the shuffled documents.
- **H2 (precondition).** The `noisy` arm is worse than the `clean` arm by at least 0.027 nats per byte.
  Prediction: 0.08, between 0.04 and 0.20; `clean` between 1.60 and 1.68 (1.6226 in
  `core-fineweb-baseline`, on another validation text).
- **H3a (backlog, heuristic arm).** The `heuristic` arm recovers at least 80 % of the gap. Its pool keeps
  almost every shuffled document, about a fifth of its bytes. Prediction: 0.50, between 0.25 and 0.75, so
  failed or undecided.
- **H3b (backlog, classifier arm).** The `classifier` arm recovers at least 80 % of the gap. Its pool keeps
  the repeated-line documents, which are real text in 80-byte pieces, and the shuffled documents it misses.
  Prediction: 0.75, between 0.50 and 0.95, so undecided.
- **H4 (backlog, control).** The `random` arm recovers at most 20 % of the gap. Prediction: 0.00, between
  -0.15 and +0.15, held if the gap is at least 0.04 nats.

The backlog states one hypothesis; H1a, H1b, H3a, H3b and H4 are its parts. Its thresholds are kept. What
is restated is the reading of the shares: decided only above the minimum gap and at 2 standard errors.

## Envelope

| quantity | bound |
|---|---|
| model | 854,272 parameters: width 128, 4 layers, 4 heads, context 256, batch 64 |
| runs | 5 arms x 3 seeds (1, 2, 3) = 15; 1,000 steps x 64 x 256 = 16,384,000 bytes each, 245,760,000 in total |
| pools | `noisy` 53,157,973 bytes (0.31 pass per run), `clean` 31,882,854 bytes (0.51 pass); the three other pools lie between; `run.py` refuses to train an arm whose budget exceeds 1.0 pass over its pool |
| evaluation | 1,024 regions of 256 bytes over the 2,707,901 bytes of held-out clean text |
| CPU before training | self-checks, pool, both filters, classifier fit: 17 s measured at full size |
| GPU | 34.3 s per run measured at this size in `core-fineweb-baseline`, so about 9 minutes for 15 runs |
| wall clock | 180 s per training run and 2,400 s for the script, both enforced. The script bound was first sized at 1,500 s and raised before the first run: two experiments sized for a quiet machine ran at half their throughput while CPU pilots of other experiments were running. |
| tier | 0, cost 0 USD |

**What was reduced from the backlog entry**, which asks for 4,921,856 parameters and 50M bytes per run, about
73 minutes of training at the measured 172k bytes per second, against 25 minutes allowed:

- model: 854,272 parameters instead of 4,921,856;
- bytes per run: 16,384,000 instead of 50,000,000.

Both are exactly the setting of `core-fineweb-baseline`, the only one whose seed spread on this corpus is
measured; the minimum gap is derived from it. With random 256-byte windows drawn from at least 31.9 MB, a
run reads at most half of its pool once: no arm can be said to memorise its pool, and this run says
nothing about what filtering does when a pool is read several times.

## Result

Run on 2026-12-20: 15 runs, 16 self-checks passed, 14.2 s of CPU before training.

Filters, on the `lm` part:

| filter | F1 | precision | recall | flags of shuffled / repeated / navigation / clean | speed |
|---|---|---|---|---|---|
| heuristic | 0.778 | 0.920 | 0.674 | 0.024 / 1.000 / 0.999 / 0.039 | 281 MB/s |
| classifier | 0.801 | 0.980 | 0.678 | 0.933 / 0.099 / 1.000 / 0.009 | 45 MB/s |
| union | 0.956 | 0.932 | 0.980 | 0.940 / 1.000 / 1.000 / 0.048 | 39 MB/s |

Training, validation loss in nats per byte, 3 seeds, mean and standard error:

| arm | pool: clean / shuffled / repeated / navigation bytes | loss per seed | mean |
|---|---|---|---|
| `clean` | 1.000 / 0 / 0 / 0 | 1.5831, 1.5910, 1.6133 | 1.5958 +/- 0.0091 |
| `noisy` | 0.600 / 0.138 / 0.128 / 0.134 | 1.6293, 1.6281, 1.6494 | 1.6356 +/- 0.0069 |
| `heuristic` | 0.808 / 0.192 / 0 / 0 | 1.6077, 1.6078, 1.6105 | 1.6087 +/- 0.0019 |
| `classifier` | 0.824 / 0.008 / 0.168 / 0 | 1.5896, 1.5925, 1.5920 | 1.5914 +/- 0.0019 |
| `random` | 0.603 / 0.140 / 0.123 / 0.134 | 1.6238, 1.6376, 1.6260 | 1.6291 +/- 0.0043 |

- **H1a failed, as predicted.** Heuristic F1 0.778 against 0.90 (predicted 0.78). It flags 2.4 % of the
  shuffled documents.
- **H1b failed, as predicted.** Classifier F1 0.801 against 0.90 (predicted 0.70 to 0.85). It flags 9.9 % of
  the repeated-line documents.
- **H1c held.** The union reaches 0.956 (predicted 0.92).
- These three numbers were seen before the accelerator run, as stated above: they are checks of the
  arguments, not blind predictions.
- **H2 held, at the low end.** `noisy` - `clean` = +0.0398 +/- 0.0114 nats against a minimum of 0.027;
  predicted 0.08, between 0.04 and 0.20. Removing 40 % of noise from the pool is worth half of what I
  expected, and `clean` itself, at 1.5958, is below its predicted range of 1.60 to 1.68.
- **H3a undecided.** The `heuristic` arm recovers 0.68 +/- 0.17 of the gap (predicted 0.50).
- **H3b undecided.** The `classifier` arm recovers 1.11 +/- 0.26 of the gap (predicted 0.75).
- **H4 undecided.** The `random` arm recovers 0.16 +/- 0.19 (predicted 0.00).

With a gap of 0.040 nats and a seed standard error near 0.009 on the two reference arms, no recovered share
is decided at 2 standard errors: the design can state the gap, not how it splits. The one ordering
the losses suggest, without a hypothesis behind it: the arm that keeps the repeated lines and drops the
shuffled words (`classifier`, 1.5914) ends where `clean` does, and the arm that does the opposite
(`heuristic`, 1.6087) ends 0.017 nats higher, which is below the 0.027 nats this design can read. Shuffled words would then be the costly noise and repeated real text nearly free; this run does
not show it.

## Does not show

- Anything about real web noise. The noise is synthetic and of three known kinds; the classifier is
  trained and tested on the same three generators, the heuristic thresholds were set without any noise
  label. The comparison between the two is not symmetric and says nothing about noise neither has seen.
- The false-positive rate of line heuristics on raw web text. The clean class is FineWeb text, which
  already passed FineWeb's own filters, line filters of this family included [@penedo2024fineweb].
- A filter on lines ending with punctuation, one of FineWeb's three custom filters. With a shuffle that keeps
  whitespace in place it would probably flag shuffled documents through their line endings; not measured.
- Which noise type costs how much loss. There is no arm with a single noise type; a recovered share mixes
  what a filter removes with how harmful that is.
- Anything beyond 0.85M parameters, 16M bytes and half a pass over the pool; nothing about downstream
  tasks, toxicity or coverage lost to filtering; the loss is measured on clean text only.
- Variance over pools. The 3 seeds are training seeds; the pool, its noise and the classifier are built
  once from one seed.
- F1 at another decision threshold than 0.5, or with another feature scaling. Frequencies are what make
  the classifier blind to repetition; counts would not be.
- Production cost. The CPU times are single-threaded Python on one machine.

## Verification

```
$ uv run python experiments/data-quality-filter-ablation/pilot.py
$ uv run llmlab run experiments/data-quality-filter-ablation
$ uv run python experiments/data-quality-filter-ablation/report.py
```

`pilot.py` reproduces the thresholds of `config.toml` from the pilot part alone. `run.py` executes its
self-checks on CPU before anything else and reports them under `self_checks`: each noise generator on a
hand-written source, the line statistics on a hand-counted page, the hashed frequencies against closed
forms, the logistic gradient against finite differences, the classifier on two hand-built classes that
share their 1-grams, F1 on a hand-built confusion matrix, the recovered share and its standard error on
hand-computed numbers, the exact noise share of every part, the disjointness of pilot, validation,
classifier-train and language-model parts by source document, and the equal byte budget of every arm.
