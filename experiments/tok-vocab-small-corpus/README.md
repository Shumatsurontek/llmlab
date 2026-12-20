# tok-vocab-small-corpus

Does a BPE vocabulary beat bytes at fixed non-embedding parameters, on a corpus of 1 MB? A reduced form of
the backlog's `tok-vocab-sweep-bpb` (`research/axes/02-tokenizers/`), which asks for a 100 MB corpus, six
vocabularies and three seeds. This one uses the corpus already in the lab, four vocabularies and two seeds.

## Hypothesis

Written before the run, on 2026-12-20.

- **H1 (backlog, transposed).** At equal token positions (16,384,000), BPE at vocabulary 1,024 reaches at
  least 5 % lower validation bits per byte than the byte model.
- **H2 (backlog, transposed).** At equal training bytes, that advantage is below 2 %.
- **Prediction, against H1.** On 1 MB the BPE models overfit: vocabulary 1,024 leaves about 398,000 training
  tokens, seen 41 times in the equal-token arm. I expect H1 to fail, and the validation loss of the
  equal-token BPE runs at vocabulary 1,024 and 2,048 to be higher at the last evaluation than at their best
  evaluation by more than 0.05 bits per byte.

## Envelope

| quantity | bound |
|---|---|
| vocabularies | 256 (bytes), 512, 1,024, 2,048; BPE trained on the training split only |
| arms | equal tokens: 1,000 steps. Equal bytes: 509, 397 and 321 steps, from 1.964, 2.522 and 3.115 bytes per token measured on the training split |
| model | 821,504 non-embedding parameters; tied embeddings add 128 per vocabulary entry |
| runs | 14 (7 configurations x 2 seeds), at most 16,384,000 tokens each |
| wall clock | 180 s per run, enforced |
| tier | 0, cost 0 USD |

## Result

One execution on 2026-12-20, 14 runs. Validation bits per byte, mean of 2 seeds (both seeds in brackets):

| arm | bytes per token (validation) | steps | wall clock | bits per byte | against bytes |
|---|---|---|---|---|---|
| byte | 1.000 | 1,000 | 35 s | 2.654 (2.678, 2.630) | |
| BPE 512, equal tokens | 1.939 | 1,000 | 36 s | 2.315 (2.312, 2.317) | -12.8 % |
| BPE 1,024, equal tokens | 2.389 | 1,000 | 37 s | 2.383 (2.393, 2.373) | -10.2 % |
| BPE 2,048, equal tokens | 2.816 | 1,000 | 38 s | 2.406 (2.410, 2.402) | -9.4 % |
| BPE 512, equal bytes | 1.939 | 509 | 18 s | 2.676 (2.663, 2.688) | +0.8 % |
| BPE 1,024, equal bytes | 2.389 | 397 | 15 s | 2.640 (2.637, 2.643) | -0.5 % |
| BPE 2,048, equal bytes | 2.816 | 321 | 12 s | 2.602 (2.606, 2.599) | -1.9 % |

The smallest difference of 2-seed means that `core-noise-floor` allows to read is 0.040 bits per byte.

- **H1 held**: at equal token positions BPE 1,024 is 10.2 % below bytes (threshold 5 %), a gap of 0.27 bits
  per byte, seven times the noise threshold.
- **H2 held**: at equal training bytes the gap is 0.5 % (bound 2 %), inside the noise. BPE 2,048 at 1.9 % is
  the only equal-bytes arm whose gap (0.052) exceeds the noise threshold, barely.
- **My prediction against H1 was wrong.** No BPE run overfits: in all 14 runs the last evaluation is the
  best one. Seeing the training tokens 41 times in 1,000 steps is not enough to memorise them with a
  0.9M-parameter model.
- What the two arms say together: at this scale a subword vocabulary does not model the text better per
  byte read; it reads more bytes per step. The same bits per byte cost 12 to 18 s with BPE against 35 s
  with bytes, two to three times less compute.
- At equal tokens the smallest vocabulary wins (512 < 1,024 < 2,048) although the larger ones read more
  bytes per step: on 1 MB, rarer tokens are learned worse, and that outweighs the extra context.
- The tokenizer itself fits the training split: BPE 2,048 packs 3.115 bytes per token on training text and
  2.816 on validation text, a 10 % gap; at 512 the gap is 1 %.
- Parameters are not equal across arms: tied embeddings add 33K (512) to 229K (2,048) parameters over the
  byte model's 854K.

## Does not show

- Anything about corpora large enough not to be memorised: the backlog experiment on 100 MB is the real test.
- Bits per byte are computed as loss per token divided by the validation split's mean bytes per token;
  evaluation windows are 256 tokens, so BPE models see more bytes of context than the byte model.
- Two seeds: differences below the noise floor of `core-noise-floor` are not differences.
- The BPE here breaks ties by smallest pair; other implementations break them differently.

## Verification

```
$ uv run llmlab run experiments/tok-vocab-small-corpus
$ uv run python experiments/tok-vocab-small-corpus/report.py
```
