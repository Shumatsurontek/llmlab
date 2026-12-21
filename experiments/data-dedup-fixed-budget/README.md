# data-dedup-fixed-budget

Does removing near-duplicates help a model at an equal budget of training bytes, and does MinHash find
what an exact hash misses? Backlog entry `data-dedup-fixed-budget` of `research/axes/01-pretraining-data/`.

The corpus is built by `run.py` from the lab's pinned FineWeb file (`corpus.py`): a pool of real documents
of 150 to 1,000 words, of which some are copied 20 times, each copy replacing every word with probability
0.05 by another word of the training vocabulary and keeping the whitespace. Copies are 30 % of the training
bytes. Every document carries its injection label, so recall and precision are counted, not estimated.

Three arms are trained on the same budget of bytes, 3 seeds each, same model and optimizer setting:

- `raw`: every training document.
- `exact`: one document kept per sha256 of its bytes. With copies that all differ from their source this
  arm is expected to be the `raw` corpus again (H1a, H3): its 3 runs are then the control that measures
  how far two trainings on the same bytes and seeds drift apart on the accelerator.
- `minhash`: one document kept per transitive cluster of documents that share a band of MinHashes.

The MinHash procedure is the one FineWeb describes in its section 3.4 [@penedo2024fineweb]: word 5-grams,
112 hashes, documents with the same hashes in any bucket are duplicates, clusters are closed transitively
and one document is kept per cluster. It is run with two band shapes on the same signatures
(`src/llmlab/data/minhash.py`, ids passed through `mix_ids`):

- `published`: 14 bands of 8 rows, the shape of the paper. Measured on CPU only, not trained.
- `wide`: 28 bands of 4 rows. This is the shape of the `minhash` training arm.

Why two shapes. A 5-word shingle survives a copy with probability 0.95^5 = 0.774, so a copy and its source
have Jaccard similarity 0.774 / (2 - 0.774) = 0.631, and two copies of one source 0.427. The closed form
`1 - (1 - s^r)^b` gives a collision probability of 0.30 and 0.015 at the published shape, 0.992 and 0.613
at the wide one. The backlog expected the published shape to find 95 % of the copies; the closed form says
it cannot, so that is hypothesis H1b and the arm that trains uses a shape that can.

Which member of a cluster is kept: the first in corpus order, which is a seeded shuffle. The paper keeps a
random one.

## Hypothesis

Written on 2026-12-20, before any deduplication pass or training run on the constructed corpus. The recall
predictions come from the closed form and from a simulation of transitive clustering on one cluster of 21
documents with independent collisions; nothing was measured on the corpus when they were written.

- **H1a (backlog, exact hash).** Exact-hash deduplication removes under 5 % of the injected copies.
  Prediction: 0 to 2 copies of about 2,200, because a copy of 150 words or more is byte-identical to its
  source with probability at most 0.95^150 = 0.0005.
- **H1b (backlog, as written).** MinHash at the published shape removes at least 95 % of the injected
  copies. **Predicted to fail**: recall between 0.35 and 0.50 (simulation: 0.43).
- **H1c (backlog, restated).** MinHash at the wide shape removes at least 95 % of the injected copies, with
  precision against the injection labels of at least 0.95. Prediction: recall above 0.99; precision between
  0.95 and 1.00, the misses being documents of the pool that already resemble each other.
- **H2 (backlog).** At equal training bytes the `minhash` arm reaches a held-out loss at least 0.01 nats per
  byte below the `raw` arm (difference of 3-seed means). Prediction: 0.02, between 0.005 and 0.05.
  The threshold is kept at 0.01 and is read as resolved only if it is at least 3 standard errors of this
  run: see "What 3 seeds resolve".
- **H3 (control).** The `exact` arm differs from the `raw` arm by less than 0.01 nats per byte. Prediction:
  the two corpora are byte-identical or differ by at most 2 documents, so the difference is the spread of
  equal-seed repeats on the accelerator.
- **H4 (added, mechanism).** On the original text of the source documents, the `raw` arm's loss is at least
  0.05 nats per byte below the `minhash` arm's, on the same bytes. Prediction: between 0.10 and 0.40.
  The same difference on training documents outside every cluster is reported as the control; prediction:
  below 0.02 in absolute value.
- **H5 (backlog, memorisation).** The share of unprompted 512-byte samples that contain a 200-byte span
  copied verbatim from the arm's own training corpus falls at least 5 times from `raw` to `minhash`.
  **Predicted undecidable**: 0 such samples in every arm. The run decides H5 only if at least 10 of the 768
  `raw` samples are flagged. The same share at 50 and 100 bytes, the share of sample bytes inside such a
  span, the part of it located in an injected cluster and the same numbers on held-out text are reported
  without a threshold; prediction for the 50-byte share located in an injected cluster: under 2 % in `raw`.

## Envelope

| quantity | bound |
|---|---|
| model | 854,272 parameters: width 128, 4 layers, 4 heads, context 256, batch 64 |
| runs | 3 arms x 3 seeds (1, 2, 3) = 9, seed by seed; 2,000 steps x 64 x 256 = 32,768,000 bytes each, 294,912,000 in total |
| corpus | first 12,000 documents of the pinned file, those of 150 to 1,000 words; 4,639 unique training documents (11.47 MB), 90 of them sources, 1,800 copies; `raw` is 6,439 documents and 16,391,546 bytes, copies 30.03 % of them; 500 held-out documents, 1,232,425 bytes |
| exposure | `raw` is read 2.00 times, so each cluster of 21 documents is seen 42.0 times; `run.py` refuses to train below 20 |
| evaluation | 1,024 regions of 256 held-out bytes; 512 regions of 256 bytes on the sources and on the control documents |
| samples | 256 per run, 512 bytes each from one NUL byte, the document separator; top-k 50 as in section 6.2 of [@lee2021deduplicating], temperature 1.0 (the paper states none) |
| CPU before training | self-checks, corpus, 3 deduplication passes, 3 span indexes: 14 s when measured |
| wall clock | 240 s per training run and 3,000 s for the script, both enforced; about 17 minutes expected: 14 s of CPU, then 9 x (68.6 s of training + 40 s of sampling at the top of the guess + evaluation). The script bound was first sized at 1,500 s and raised before the first run: two experiments sized for a quiet machine ran at half their throughput while CPU pilots of other experiments were running |
| tier | 0, cost 0 USD |

The corpus figures above come from building the corpus on CPU on 2026-12-20; the build is deterministic in
the seed of `config.toml`. H1a was written with an estimate of 2,200 copies; the build gives 1,800.

**What was reduced from the backlog entry**, which asks for 4,921,856 parameters and 50M bytes per run, about
44 minutes of training at the measured 172,404 bytes per second, against a budget of 25 minutes here:

- The model: 4.92M parameters at context 512 becomes 0.85M at context 256. At 491,408 bytes per second
  (`core-throughput-ladder`), 2,000 steps take 68.6 s (34.3 s measured per 16,384,000 bytes), so 9 runs train
  in 10.3 minutes. The 0.85M model is also the only one with a tuned optimizer setting and a measured seed
  spread on this corpus (`core-fineweb-baseline`); the 4.9M model has neither, and its throughput was
  measured at context 256 only.
- The bytes per run: 50M becomes 32.8M.
- The samples: 1,000 per run becomes 256. `llmlab.sample.generate` recomputes the whole window for every
  new byte, about 25M token-positions per run. Its speed on the accelerator was never measured: 20 to 40 s
  per run is a guess, and `sample_seconds` in the result replaces it.
- The corpus is sized to the budget, not to the backlog: copies are 0.3 of the training bytes whatever the
  corpus size, so the number of times a cluster is seen is 21 x budget / corpus bytes. At 16.4 MB that is 42.

Cost of the reduction: a model 6 times smaller memorises less, so H4 and H5 are less likely to show.

**What 3 seeds resolve.** The seed standard deviation measured on FineWeb is 0.0033 nats (3 seeds, this
model, 16.4M bytes, the 100 MB corpus). If it holds here, the standard error of a difference of two 3-seed
means is 0.0033 x sqrt(2/3) = 0.0027, and 0.01 nats is 3.7 standard errors: resolvable. Three caveats. That
0.0033 is itself an estimate on 2 degrees of freedom, on another corpus size and half the budget. This run
therefore re-measures it: `report.py` pools the seed variance of the three arms (6 degrees of freedom) and
calls a difference resolved only above 3 pooled standard errors; if the pooled deviation exceeds 0.0041,
0.01 nats is no longer resolved and H2 is recorded as undecided, not as held or failed. And 3 seeds cannot
separate differences below about 0.008 nats in the best case, nor say anything about another draw of the
corpus: there is one corpus seed. The Shakespeare threshold of 0.023 nats is not used: it was measured on a
1 MB corpus with overlapping evaluation regions.

## Result

Run on 2026-12-20: 9 runs, 19 self-checks passed. Corpus: 6,439 documents, 16,391,546 bytes, of which 1,800
injected copies of 90 sources hold 30.0 % of the bytes; a copy has Jaccard 0.635 with its source.

Deduplication, against the injection labels:

| pass | removed | recall | precision |
|---|---|---|---|
| exact hash | 0 | 0.0000 | n/a |
| MinHash, published shape (14 x 8) | 682 | 0.3789 | 1.0000 |
| MinHash, wide shape (28 x 4) | 1,791 | 0.9944 | 0.9994 |

Training at 32,768,000 bytes per run, loss in nats per byte:

| arm | passes over its corpus | held-out, per seed | mean | on the source documents | on control documents |
|---|---|---|---|---|---|
| `raw` | 2.00 | 1.5175, 1.5130, 1.5151 | 1.5152 | 1.2733 | 1.4752 |
| `exact` | 2.00 | 1.5182, 1.5162, 1.5157 | 1.5167 | 1.2774 | 1.4791 |
| `minhash` | 2.85 | 1.5003, 1.4888, 1.4919 | 1.4937 | 1.4859 | 1.4513 |

- **H1a held.** The exact hash removes no copy (predicted 0 to 2).
- **H1b failed, as predicted.** At the published shape recall is 0.3789 against 0.95 (predicted 0.35 to
  0.50). That shape is tuned for a higher similarity than these copies have; it is not a defect of the
  published pipeline.
- **H1c held.** At the wide shape recall is 0.9944 and precision 0.9994; one removed document is outside
  the labels.
- **H2 held.** `raw` - `minhash` = +0.0215 nats on held-out text (predicted 0.02), above both the 0.01
  threshold and 3 standard errors of this run (0.0092).
- **H3 held.** `raw` and `exact` train on the same bytes and differ by 0.0015 nats: this is an A/A pair,
  and it measures the noise of the comparison above.
- **H4 held.** On the original text of the copied sources, `raw` is 0.2125 nats better than `minhash`
  (predicted 0.10 to 0.40): the duplicated model spends its capacity on the 90 sources. On training
  documents outside every cluster `minhash` is 0.0239 better; I predicted under 0.02 in absolute value,
  which is wrong by 0.004 and has the sign one expects from reading those documents 2.85 times instead of 2.
- **H5 undecided, as predicted.** No sample of any arm contains a 50-byte span of its training corpus,
  let alone 200 bytes: 0 of 768 in `raw`, 0 of 768 in `minhash`. A 0.85M-parameter model that has seen each
  cluster 42 times does not emit it verbatim; the memorisation claim needs a larger model or more
  exposures.

The held-out gain and the cost are the same mechanism read from two sides: at equal bytes, 30 % duplicated
text buys 0.21 nats on 90 documents and costs 0.02 nats everywhere else.

## Does not show

- Web duplication. Injected word substitutions are not templates, mirrors or re-crawls, and the copies of
  one source differ from each other more than they differ from it.
- A separation of duplication from noise: 5 % of the words of every copy are random words, so `raw` carries
  1.5 % of noise words that `minhash` removes with the copies. A model that reserves 1.5 % of its
  probability for a random word at each word pays about 0.0025 nats per byte; part of H2 can be that.
- The published disagreement on global deduplication at hundreds of billions of tokens
  [@penedo2024fineweb] [@lee2021deduplicating]: a 0.85M-parameter byte model that reads 16 MB twice is in
  no regime those studies cover.
- Deduplication that replaces removed text with new text: here the deduplicated arms reread a smaller
  corpus (2.9 times against 2.0), they do not get fresh documents.
- The memorisation measure of [@lee2021deduplicating], which counts tokens inside a 50-token span over
  100,000 samples: this run has 256 samples per run, spans in bytes, and a model too small to recite.
  Prompted extraction is not measured.
- Whether the wide band shape is safe on a real crawl: its collision probability is 0.20 at similarity 0.3,
  and precision is measured on 4,639 documents that FineWeb had already deduplicated.
- The exact tokenisation of the paper: words here are runs of non-whitespace bytes, the paper uses an
  English word tokenizer it does not specify further.
- More than one corpus draw, one substitution rate, one number of copies.

## Verification

```
$ uv run llmlab run experiments/data-dedup-fixed-budget
$ uv run python experiments/data-dedup-fixed-budget/report.py
```

CPU validation on 2026-12-20, none of it a result: the whole script with a 21,696-parameter model for 30
steps per run, and with the real model for 24 steps and 8 samples per run; the part before training at the
real configuration. `mix_ids` is applied as the lab requires, but no self-check here would fail without it:
the word ids are already scattered by CRC-32.

`report.py` prints the self-checks, the deduplication table and one line per hypothesis with the measured
number against its threshold. Before training, `run.py` executes on CPU and lists under `self_checks`:
word shingles and the Jaccard of a hand-built pair against values derived by hand; the collision rate of
that pair over 2,000 hash families against `1 - (1 - s^r)^b` for both shapes, and against the core's
`band_matches`; exact-hash and MinHash roots and the recall and precision count on hand-built corpora; the
substitution on a hand-built document; the span search against planted spans and against a brute-force
search; then, on the real corpus, the duplicate share, the number of copies per source, the substitution
rate recounted from the documents, the copy-to-source Jaccard against 0.631, the exact-hash removals against
a recount of byte-identical documents, the absence of any shared document or MinHash band between held-out
and training text, the equal budget of the three arms and the number of times a cluster is seen.
