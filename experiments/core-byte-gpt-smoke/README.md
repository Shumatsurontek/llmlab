# core-byte-gpt-smoke

The first run through the whole chain: checksum-pinned data, byte tokenizer, decoder-only GPT, bounded training
on MPS, deterministic evaluation, immutable `results.json`. Its job is to prove the harness, not to be a good model.

## Hypothesis

Written before the run, on 2026-12-20:

- **H1.** After 1000 steps (16.384 M byte tokens seen), validation loss is below the cross-entropy of a unigram
  byte model fitted on the training split and scored on the same validation split.
- **H2 (prediction, not a criterion).** Validation loss lands between 1.7 and 2.1 nats per byte. Reasoning: a
  0.85 M-parameter model at this token budget is far smaller and shorter-trained than the usual character-level
  demonstrations on this corpus, so it should clearly learn spelling and local syntax but stay well above them.
- **H3 (prediction).** The run fits in 180 s of wall clock on the M5 Max GPU. Throughput on MPS for a model this
  small was unknown before the run; if it does not fit, the run fails and no result is written.

## Envelope

| quantity | bound |
|---|---|
| parameters | 854,272 (closed form, asserted in `tests/test_models_gpt.py`) |
| tokens seen | 1000 steps × 64 × 256 = 16,384,000 = `max_tokens` |
| wall clock | 180 s, enforced; exceeding it raises `EnvelopeExceeded` |
| data | 1,115,394 bytes, sha256 pinned (trust on first use: the digest was computed from the file as downloaded on 2026-12-20, not taken from a publisher) |
| tier | 0 (this machine, MPS), cost 0 USD |

## Result

Run on 2026-12-20, Apple M5 Max, PyTorch 2.11.0 on MPS, one seed. Numbers are from `results.json`.

| metric | value |
|---|---|
| validation loss | 1.8106 nats per byte (2.612 bits) |
| unigram baseline, same split | 3.3475 nats per byte |
| last training loss | 1.6556 nats |
| wall clock | 34.4 s of 180 s |
| throughput | 475,993 tokens/s over the whole run, 488,706 over steps 21 to 1000 |

| step | train loss | validation loss |
|---|---|---|
| 250 | 2.324 | 2.358 |
| 500 | 1.964 | 2.048 |
| 750 | 1.738 | 1.877 |
| 1000 | 1.656 | 1.811 |

- **H1 held**: 1.811 < 3.348.
- **H2 held**: 1.811 is inside the predicted 1.7–2.1 band.
- **H3 held**: 34.4 s, about a fifth of the envelope.
- Validation loss was still falling at the last evaluation: the run is under-trained, as expected of a smoke run.

This is the fourth execution of the same config and seed on the same day. The first three ran while the
core code was still being written; they were never committed, so each was deleted and rerun in order that
the recorded result comes from the code that ships. The fourth was needed because the results file format
changed to hold several runs per experiment. None of the intervening edits touched the model, the data
order or the optimizer. The four executions gave:

| execution | validation loss (nats) | throughput (tokens/s) |
|---|---|---|
| 1 | 1.8133 | 435,356 |
| 2 | 1.8108 | 471,554 |
| 3 | 1.8101 | 468,296 |
| 4 (recorded) | 1.8106 | 475,993 |

**MPS runs here are not bit-reproducible**: same seed, a spread of 0.003 nats. `core-noise-floor` measures
that spread properly, together with the seed-to-seed spread, which is five times larger.

## Does not show

- Nothing about model quality at useful scale: one corpus of 1.1 MB, one seed, no hyperparameter search.
- Nothing about the optimizer, the architecture or the tokenizer being good choices; they are the defaults that
  later experiments vary one at a time.
- Beating a unigram model is a floor that any working sequence model clears. It shows the pipeline learns, not
  that it learns well.
- Throughput measured here includes a `loss.item()` synchronisation every step and is not a tuned benchmark.

## Verification

```
$ uv run pytest -q tests/test_models_gpt.py tests/test_train.py tests/test_run.py
$ uv run llmlab run experiments/core-byte-gpt-smoke
$ uv run llmlab run experiments/core-byte-gpt-smoke    # must exit 2: results are immutable
```
