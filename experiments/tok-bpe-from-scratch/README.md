# tok-bpe-from-scratch

Is the lab's byte-level BPE (`src/llmlab/tokenizers/bpe.py`, the algorithm of [@sennrich2016neural] on
bytes) correct against something it did not write, and how much does an incremental pair count buy over
recounting every pair before every merge? Backlog entry: `research/axes/02-tokenizers/backlog.toml`.

## Adaptations to the backlog entry

- **The external reference cannot train.** The backlog names minbpe, which is not a package; code is not
  downloaded and executed here. The stand-in is `tokenizers==1.0.0`, pinned in `pyproject.toml`. That
  build has no trainer: there is no `tokenizers.trainers` module, no `train*` method on `Tokenizer` or
  `CompiledTokenizer`, and the word "train" appears in its stubs only inside `from_pretrained`. It loads
  a vocabulary and a merge list, then encodes and decodes. No other tokenizer library is installed.
  So "the same 3,840 merges as an external trainer" has nothing to be compared with on this machine.
- **What the external library is used for instead: the encoder.** A `tokenizers.models.BPE` is built from
  the lab's 4,096 tokens and 3,840 merges with `byte_level = true`, `normalizer = None`,
  `pre_tokenizer = None`, `piece_normalizer = None`, decoder `ByteLevel`, one thread. With these settings
  the whole text is one piece and the model sees raw bytes, which is the lab's setting; no restriction to
  whitespace-delimited words was needed. Tokens are keyed by string in that library, a byte being its
  character in the GPT-2 byte-to-unicode alphabet. `run.py` asserts that alphabet against the library on
  every byte a Python `str` can produce (13 byte values never occur in UTF-8 and cannot be probed).
- **Merge-list parity is between two lab-side trainers.** The core trainer is compared with
  `train_bpe_incremental` in `bpe_local.py`, written for this experiment with a different algorithm (a
  linked list of tokens, the positions of every pair, a heap). Same author, same reading of the
  specification: this catches implementation errors, not a shared misunderstanding of BPE.
- **Tie-breaking is measured instead of observed.** With no external merge list, the divergence a foreign
  trainer could show is produced on purpose: the incremental trainer is run a second time breaking ties
  to the *largest* `(left, right)` pair, the opposite of the lab's rule, and compared with the core.
- **The trainer sees the first 90 % of the file**, 1,003,854 of 1,115,394 bytes, exactly what
  `load_bpe_splits` gives a `tokenizer = "bpe"` run, so that the validation text (111,540 bytes) is unseen.
  The round trip is on the whole file.
- **Two rescan-per-merge loops exist.** The core trainer already recounts every pair before every merge,
  vectorised in numpy. The "naive loop" of the backlog is taken to be the pure-Python one
  (`train_bpe_rescan`, the shape of the reference in `tests/test_tokenizers_bpe.py`); both are timed.
- `seed` is carried because the harness requires it; nothing here is random.

## Hypothesis

Written before the run, on 2026-12-20. Seen before writing: the library's API; on the whole file at
vocabulary 512, the external encoder returned the lab's ids, the core trainer took 2.6 s, the external
encoder 0.05 s against 0.14 s for `apply_merges`. Nothing at vocabulary 4,096, no timing of the two local
trainers.

- **H1 (backlog, as written).** "The same 3,840 merges as an external reference." Not testable: see the
  first adaptation. Recorded as not tested, which is not a hold.
- **H2 (trainer parity, replaces H1).** At vocabulary 4,096 on the training split the incremental trainer
  returns the core trainer's 3,840 merges in order (3,840 of 3,840, no divergence) and the same ids.
- **H3 (external encoder parity).** The 4,096 tokens are 4,096 distinct byte strings, so the vocabulary is
  representable in the external library, and that library returns exactly the ids of `apply_merges` on
  the training split and on the validation split: 0 differing positions, equal lengths.
- **H4 (round trip, backlog).** 100 %: decoding the encoding gives back the 1,115,394 bytes of the file
  for the core merges, for the incremental merges and for the external library; the ids the incremental
  trainer returns decode to the training split.
- **H5 (speed, backlog).** At 3,840 merges the incremental trainer is at least 50 times faster than the
  pure-Python rescan loop. Expected: about 100 times (rescan about 600 to 1,000 s, extrapolated;
  incremental 5 to 10 s). The rescan figure is an extrapolation from a run bounded to 3 minutes, scaled by
  the number of tokens scanned.
- **H6 (speed, against the lab's trainer).** The core trainer takes about 30 s at 4,096 and the incremental
  trainer is 3 to 8 times faster, so the 50 times of H5 does **not** hold against the vectorised rescan.
  At the small vocabulary where the pure-Python rescan is actually measured, the measured ratio is also
  below 50, because building the pair index costs as much as many merges.
- **H7 (the extrapolation rule).** The rule of H5, applied to the core trainer where the full run is
  affordable, predicts its time at 4,096 from its time at the small vocabulary within 25 %.
- **H8 (tie-breaking).** Breaking ties to the largest pair instead of the smallest, the merge list first
  differs from the core's between merge 50 and merge 400, at a step where the two chosen pairs have equal
  counts. The two final vocabularies share at least 95 % of their byte strings and the validation text
  encodes to lengths within 0.5 % of each other.
- **H9 (encode speed, side measurement).** The external library has no trainer to time; its encoder, on
  one thread, is at least 10 times faster than `apply_merges` on the training split at 4,096.

### After the first attempt

Written on 2026-12-20, after the blocked run described under `## Envelope` and before the recorded run.

The first `llmlab run` wrote nothing: the rescan trainer passed its 60 s bound at vocabulary 763 of 768.
A calibration right after gave 1.40 s for 8 rescan merges against 0.46 s in dry run 1: the machine was
3.0 times slower than when the run was sized. `max_wall_seconds` was not raised. Two changes:

- The rescan vocabulary goes from 768 to 496 (240 merges, about 36 s at the slow rate, 12 s at the fast
  one). The pre-registered extrapolation of H5 now spans about 8 times the tokens scanned.
- Because H5 looks close to its threshold and that extrapolation is long, a second estimate of the rescan
  time is added, not to replace the rule H5 was written with but to stand next to it. The 3,840 merges
  are cut into 32 strata of 120; at the middle merge of each stratum the token list is rebuilt and one
  rescan step is timed (the loop body of `train_bpe_rescan`, which must pick the merge the other trainers
  picked). The estimate is 120 times the sum of the 32 step times, each the minimum of 3 rounds. It is
  an interpolation along the real trajectory, still not a measured run.

- **H10 (the sampled-step estimate).** On the measured prefix (240 merges, 2 strata) the estimate is
  within 10 % of the measured rescan time. At 4,096 it is 1.10 to 1.40 times the extrapolation of H5,
  because a rescan step costs more per token as the number of distinct pairs grows (61 ns per token over
  the first 8 merges, 78 ns over the first 1,024 in the dry runs).
- H5 keeps its rule and its threshold. If the two estimates fall on different sides of 50, both are
  stated and H5 is recorded as failed under its own rule.

## Envelope

| quantity | bound |
|---|---|
| work | training split of 1,003,854 bytes; core and incremental trainers at vocabulary 4,096 and 496, pure-Python rescan at 496, 32 sampled rescan steps: 3 timed rounds, every trainer once per round so that a load change hits all of them; two more incremental runs (the replay list, the opposite tie rule); about 12 passes of `apply_merges`; 3 external encodes |
| rescan bound | 60 s per run, 180 s for the three, checked before every merge: a run that passes it raises and nothing is written. 240 merges take about 12 s on the quiet machine of dry run 1 and about 27 s at the rate of dry run 4 |
| memory | 0.57 GB peak resident, measured on dry run 1; the pair index holds one Python set entry per token |
| wall clock | 900 s, enforced by the runner; CPU only, no accelerator slot. About 150 s expected at the rate of dry run 1 and 360 s at the rate of dry run 4 |
| tier | 0, cost 0 USD |

Sizing dry runs of `run.py`, reduced parameters, results not kept. They ran after the hypotheses H1 to H9
were written; what they showed is listed so that the reader knows what was already known.

| dry run | vocabulary / rescan vocabulary / repeats | wall | what it showed |
|---|---|---|---|
| 1 | 768 / 264 / 1 | 10 s | core 4.6 s, incremental 1.1 s, rescan 57 ms per merge |
| 2 | 2,048 / 1,280 / 1 | 70 s | rescan 37.9 s for 1,024 merges, core 14.8 s, incremental 1.5 s; external ids identical; external encode 6.3 times faster than `apply_merges` |
| 3 | 768 / 264 / 2 | 36 s | the same work 2.2 times slower: other jobs share the machine |
| first `llmlab run` | 4,096 / 768 / 3 | about 3 min, not timed | blocked by the rescan bound, nothing written; see "After the first attempt" |
| 4 | 768 / 320 / 1, 8 strata | 31 s | after H10 was written: sampled-step estimate 1.33 times the extrapolation at 768, prefix error +1.4 %; core 8.5 s, still the slow rate |

- A merge list at a smaller vocabulary is a prefix of the one at 4,096, so dry run 1 already fixed the
  index of H8's first divergence: merge 91, a tie at 1,237 occurrences. The rest of H8 was open
  (95.6 % shared strings at 2,048, against a threshold of 95 %).
- The absolute times expected in H5 are already wrong: the rescan loop is about 5 times faster than I
  expected and the incremental trainer about 4 times faster. The thresholds were not touched.
- H9 already looks lost (6.3 times at 2,048 against a threshold of 10 at 4,096); not touched either.

## Result

One recorded execution on 2026-12-20, 330.6 s of 900 s, after one blocked attempt that wrote nothing.
The machine was shared and slow during the run (core trainer 58.8 s at 4,096; dry run 2 had 14.8 s at
2,048): read the ratios, not the seconds. All numbers below are printed by `report.py`.

| trainer | vocabulary | min s | max s | max / min over 3 rounds |
|---|---|---|---|---|
| rescan, pure Python | 496 | 24.405 | 26.241 | 1.08 |
| core (rescan in numpy) | 496 | 4.090 | 4.456 | 1.09 |
| incremental | 496 | 1.647 | 1.793 | 1.09 |
| core (rescan in numpy) | 4,096 | 58.813 | 60.097 | 1.02 |
| incremental | 4,096 | 3.584 | 4.163 | 1.16 |
| rescan, extrapolated by tokens scanned (x 8.879) | 4,096 | 216.7 | | not a measurement |
| rescan, from 32 sampled steps | 4,096 | 379.0 | | not a measurement |

- **H1 not tested.** `tokenizers==1.0.0` exposes no trainer entry point (`[]`). Not a hold.
- **H2 held.** 3,840 of 3,840 merges identical in order between the core and the incremental trainer, no
  divergence, ids identical; both merge lists hash to `075ea27f...425248`.
- **H3 held.** 4,096 distinct byte strings. The external encoder returns the lab's ids with 0 differing
  positions on the training split (265,200 tokens for 1,003,854 bytes), the validation split (33,248
  tokens for 111,540 bytes) and the whole file (298,448 tokens), with `normalizer`, `piece_normalizer`,
  `pre_tokenizer` and `post_processor` all `None`, `byte_level` true, 1 thread, 243 byte values checked.
- **H4 held.** Every round trip is exact: core and incremental merges on the 1,115,394 bytes, the ids both
  trainers return on the training split, and the external library on all three texts.
- **H5 held, as a bracket and not as a number.** Under its own rule the rescan loop would take 216.7 s and
  the incremental trainer is 60.5 times faster; from the sampled steps, 379.0 s and 105.7 times. Both are
  above 50. The first figure is too low (H7: the same rule underestimates the core by 38.3 %) and the
  second too high (see H10), so the ratio lies between 60 and 106. The seconds I expected were too high
  for both trainers (600 to 1,000 s and 5 to 10 s); the expected ratio "about 100" is at the top of the
  bracket.
- **H6 failed.** The incremental trainer is 16.4 times faster than the core at 4,096, not 3 to 8 times.
  The part that mattered is true: 16.4 is far below 50, and at vocabulary 496, where the pure-Python
  rescan is really measured, the ratio is 14.8. The 50 times of the backlog is reached only against the
  pure-Python loop and only once the index build is amortised over thousands of merges.
- **H7 failed.** Scaling by tokens scanned predicts 36.3 s for the core at 4,096; it took 58.8 s, an error
  of -38.3 % against a bound of 25 %. A rescan step does not cost a fixed time per token.
- **H8 failed on one clause, by 3 strings.** With ties broken to the largest pair, 91 of 3,840 merges are
  identical in order; the first difference, at merge 91, is a tie (`k` + `e ` against `u` + `n`, 1,237
  occurrences each), as predicted. The validation text encodes to 33,248 against 33,285 tokens (+0.111 %,
  bound 0.5 %). But the vocabularies share 3,889 of 4,096 byte strings, 94.95 % against a bound of 95 %.
- **H9 held on the minima, inside the noise.** External encode 0.195 s (compile included, max / min 1.33)
  against 2.043 s for `apply_merges` (max / min 1.16): 10.5 times, threshold 10. The slowest external
  sample would give less than 10; do not build on this margin.
- **H10 failed.** On the measured prefix the sampled-step estimate is 25.95 s against 24.40 s, +6.3 %
  (bound 10 %), but at 4,096 it is 1.75 times the extrapolation, outside the expected 1.10 to 1.40.
  Part of that excess is an artefact of `run.py`: see below.

What the run shows beyond the verdicts:

- **Ties are the rule.** At 3,245 of 3,839 steps, at least, the merged pair has the same count as the next
  merged pair (the last merge has 17 occurrences, the first 25,010). A foreign trainer with any other tie
  rule leaves the lab's merge list at merge 91 and still ends with a vocabulary 95 % identical and a
  validation length 0.1 % away. "The same 3,840 merges" is a test of the tie rule, not of BPE; against a
  foreign trainer the criteria to pre-register are the first 91 merges, a tie at the first divergence,
  and the encoded length.
- **The core trainer is the slow one that matters.** Every `tokenizer = "bpe"` run at 4,096 pays the core
  trainer once per cache miss; an incremental pair count in pure Python does the same work 16.4 times
  faster here, at 0.57 GB of memory for 1 MB of text. Replacing it is a core change, its own unit of work.
- **A flaw in the sampled-step estimate, found after the run.** `time_sampled_rescan_steps` rebuilds each
  token list with `ndarray.tolist()`, which makes one new `int` object per token above 256, where the real
  loop appends the same object for every occurrence of a token. A check run by hand after the record, not
  in `results.json`, timed the same step on both kinds of list: 1.03 times slower with new objects at
  merge 60, 1.18 at merge 180, 1.4 to 1.6 from merge 1,020 on. The prefix check of H10 covers only the
  first two strata, where the artefact is smallest, so it did not catch it. The 379.0 s is therefore an
  upper bound, and the result is the bracket of H5. A single trustworthy figure needs a new experiment:
  one unbounded rescan run, about 5 minutes at this machine's slow rate.

## Does not show

- **Agreement with any external trainer.** Two trainers by the same author agree or not; whether minbpe,
  the Rust trainer of upstream `tokenizers` or SentencePiece would produce these merges is untested and
  needs a dependency that can train, which is the owner's decision.
- **How a real foreign trainer breaks ties.** One alternative rule is tried. A foreign trainer can use
  another (first occurrence, hash order) and can also count overlapping pairs differently (`aaa`), which
  this experiment cannot reveal.
- **The external encoder on non-ASCII text.** The corpus has 65 distinct byte values, all below 128.
  Multi-byte UTF-8 goes through the three lab-side trainers on a 7 kB input only, and through the external
  library only without merges. Invalid UTF-8 cannot be given to that library at all.
- **Speed anywhere else.** One shared machine at an unknown load, 1 MB, CPython. The rescan time at 4,096
  is bracketed by two estimates, not measured. Nothing here is a compiled trainer, and the incremental
  trainer's memory (0.57 GB for 1 MB) rules it out beyond a few tens of megabytes as written.
- **That the load slowed every trainer alike.** The rounds interleave the trainers, which protects the
  ratios against drift, not against a load that hurts numpy more than pure Python or the reverse.
- **The quality of the vocabulary for a model**, behaviour on multilingual or adversarial Unicode, or
  training on the corpora frontier tokenizers are fitted on (backlog entry).

## Verification

```
$ uv run llmlab run experiments/tok-bpe-from-scratch
$ uv run python experiments/tok-bpe-from-scratch/report.py
$ uv run pytest tests/test_tokenizers_bpe.py
```

`report.py` was written before the run; it holds the thresholds of H5 to H10 as named constants and prints
the verdict each one gives. `run.py` asserts that the three trainers agree on five small inputs (multi-byte
text, overlapping runs, the two error cases) and on the training split at vocabulary 496, and that a
rescan step picks the recorded merge at each of the 32 sampled steps up to merge 3,780; a failed assertion
writes no result. `tools.repo_checks experiments` reports nothing for this directory; on 2026-12-20 it
reported violations for other experiments being written at the same time.
