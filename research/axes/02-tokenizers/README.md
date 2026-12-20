# Axis 02 — Tokenizers

State of the art written on 2026-12-20. References are unverified until `scripts/verify-refs` resolves them.
Every number attributed to a paper is that paper's own report, not a result of this lab. Lab numbers come from
`experiments/core-byte-gpt-smoke/results.json`.

The short version: the algorithms are simple and settled; what is not settled is *why* one tokenizer trains a
better model than another. The three intrinsic metrics everyone reports (compression, fertility, parity) have each
been shown not to predict downstream quality, so this axis treats them as cost metrics, not quality metrics.

## Foundations

**Definitions.** A tokenizer is a pair of maps `encode: Σ* → V*` and `decode: V* → Σ*` over a finite vocabulary
`V`. It is lossless when `decode(encode(s)) = s` for every string `s`. The lab's `ByteTokenizer`
(`src/llmlab/tokenizers/byte.py`) is the degenerate case: `|V| = 256`, one token per UTF-8 byte, no training.

**Byte pair encoding (BPE).** Start from a base alphabet `V_0` (characters in the original formulation, the 256
byte values in byte-level BPE) and a corpus segmented into base symbols. Repeat `M` times:

```
(a*, b*) = argmax_(a,b) count(a b)        # most frequent adjacent pair
V_(k+1)  = V_k ∪ {a*b*}                   # new symbol, every occurrence of "a* b*" is replaced
```

The final vocabulary size is `|V_0| + M`, and `M` is the algorithm's only hyperparameter [@sennrich2016neural].
The original algorithm does not count pairs that cross word boundaries [@sennrich2016neural]; byte-level
implementations enforce the same constraint with a pre-tokenization regex that splits text into chunks inside
which merges are allowed [@minbpe]. Encoding replays the merges in the order they were learned. Worked example:
on `aaabdaaabac`, three merges over the 256 byte tokens give `[258, 100, 258, 97, 99]` [@minbpe]. BPE is greedy
and deterministic, so it yields one segmentation and no probabilities [@kudo2018subword].

**Unigram language model.** A segmentation `x = (x_1, …, x_m)` of a sentence `X` has probability

```
P(x) = ∏_i p(x_i),   Σ_(v ∈ V) p(v) = 1
x*   = argmax_(x ∈ S(X)) P(x)                       # Viterbi over the segmentation lattice
L    = Σ_s log Σ_(x ∈ S(X_s)) P(x)                  # marginal likelihood, maximised by EM
```

Training is top-down, the opposite of BPE: build a large seed vocabulary, run EM with the vocabulary fixed,
compute for each piece the loss in `L` if it were removed, keep the top η% (the paper's example is 80%), and
repeat until the target size, always keeping single characters to avoid out-of-vocabulary input
[@kudo2018subword]. Because the model is probabilistic, a segmentation can be sampled instead of maximised,
`P(x_i | X) ≈ P(x_i)^α / Σ_j P(x_j)^α` over the l best candidates, which is the "subword regularization"
data-augmentation scheme [@kudo2018subword].

**WordPiece.** At inference, WordPiece splits each word greedily: take the longest vocabulary entry that prefixes
the word, then the longest entry (with a continuation prefix, `##` by default) that prefixes the remainder; a
word longer than a fixed limit (100 characters by default) or with no match becomes the unknown token
[@tokenizers]. This is lossy by construction. In the reference Rust library the WordPiece trainer is a thin
wrapper around the BPE trainer configured with the `##` prefix [@tokenizers], so "WordPiece versus BPE" in that
library is a difference in *segmentation*, not in vocabulary learning. The original WordPiece training criterion
is not sourced in this review (see the last paragraph of "Known limits and controversies").

**SentencePiece is a library, not an algorithm.** It implements both BPE and the unigram model, trains on raw
sentences without a language-specific word splitter, and escapes whitespace as the symbol `▁` (U+2581) so that
detokenization is a plain string join [@kudo2018sentencepiece] [@sentencepiece].

**Cost identities.** For a text of `B` bytes encoded into `T` tokens, with `W` whitespace-separated words:

```
bytes per token      c  = B / T
fertility            f  = T / W                         # [@ali2024tokenizer]
parity (A vs B)      ρ  = T_A / T_B  on parallel text, target ≈ 1    # [@ali2024tokenizer]
normalized length    NSL = Σ_i |τ(D_i)| / Σ_i |τ_ref(D_i)|           # [@dagan2024getting]
bits per byte        BPB = (total loss in nats) / (ln 2 · B) = L_token / (ln 2 · c)
```

`BPB` is the only loss in this list that can be compared across tokenizers, because per-token loss `L_token`
changes meaning whenever `c` changes. The byte baseline scores 2.616 bits per byte (where `c = 1`).

**Vocabulary size against model size.** In the lab's GPT with tied embeddings the parameter count is
`821,504 + d·|V|` with `d = 128` (closed form in `tests/test_models_gpt.py`). The table shows what a vocabulary
sweep does to a model this small:

| vocabulary | parameters | share in the embedding table |
|---|---|---|
| 256 | 854,272 | 3.8% |
| 1,024 | 952,576 | 13.8% |
| 4,096 | 1,345,792 | 39.0% |
| 8,192 | 1,870,080 | 56.1% |

A larger vocabulary buys shorter sequences (higher `c`, so more bytes fit in a fixed context) and pays with a
larger table whose rows are each seen less often. That trade-off has no closed-form optimum; see "Recent
advances" for the empirical evidence.

**Entropy patching.** A learned alternative to a fixed vocabulary: a small byte-level language model gives the
next-byte entropy `H(x_t)`, and a patch boundary is placed where `H(x_t) > θ_g` (global threshold) or where
`H(x_t) − H(x_(t−1)) > θ_r` (relative threshold) [@pagnoni2025byte].

## Founding papers

- **BPE for subwords** [@sennrich2016neural]. Introduced subword units for open-vocabulary translation and
  reported gains of 1.1 and 1.3 BLEU over a back-off dictionary baseline on WMT 15 English→German and
  English→Russian. Its experiments used 59,500 and 89,500 merges.
- **Unigram LM and subword regularization** [@kudo2018subword]. The probabilistic tokenizer above; gains are
  reported mainly in low-resource and out-of-domain settings.
- **SentencePiece** [@kudo2018sentencepiece]. Subword training directly from raw sentences, validated on
  English–Japanese translation, where the paper reports comparable accuracy.
No WordPiece paper is registered: the behaviour described above is read from source code [@tokenizers]. No
founding paper for plain byte-level models is registered either (see the last paragraph of "Known limits and
controversies"); byte-level modelling is covered through the two recent papers that study it against subwords
[@pagnoni2025byte] [@gigant2026decoupling].

## Recent advances

- **Tokenizer choice measured at scale** [@ali2024tokenizer]. 24 tokenizers (BPE and Unigram, two libraries,
  vocabularies 33k/50k/82k/100k, English and multilingual), each used to train a 2.6B-parameter model on about
  52B tokens. Reported: fertility and parity "are not always predictive" of downstream performance; 33k/50k is
  better for English while larger vocabularies are better for multilingual models; a multilingual tokenizer
  over five European languages needs about three times the English vocabulary; a poorly matched tokenizer raises
  training cost by up to 68% on a given dataset; SentencePiece BPE on average beats the other library's BPE.
- **Compression is not the explanation** [@schmidt2024tokenization]. PathPiece finds the minimum-token
  segmentation for a vocabulary by shortest path in `O(nL)`. Across 64 models (350M to 2.4B parameters) and 10
  tasks, the correlation between corpus token count and accuracy is weak (Pearson 0.241); pre-tokenization and
  initialising the vocabulary from BPE matter more; vocabulary sizes 32,768 to 49,152 make no clear difference.
- **Code tokenizers** [@dagan2024getting]. On code at 32k, normalized sequence length against the Llama
  tokenizer is 0.69 with no pre-tokenization, 0.81 with the GPT-4 regex and 0.86 with the paper's "Punct"
  regex; training data moves it by only 5 to 6 points; 32k→100k moves the GPT-4 variant from 0.81 to 0.74.
  Skipping pre-tokenization maximises compression "at significant cost to performance", and vocabulary size
  (32k to 256k) shows no significant effect on HumanEval. A pretrained model's tokenizer can be swapped if
  fine-tuning runs long enough (more than 50B tokens).
- **Numbers** [@singh2024tokenization]. GPT-3.5 and GPT-4 have a token for every 1-, 2- and 3-digit number while
  other model families use single digits. Forcing right-to-left 3-digit grouping (by inserting commas) improves
  arithmetic over the default left-to-right grouping; errors under left-to-right grouping are systematic, and
  the gap narrows as models scale. The left-to-right grouping comes from the pre-tokenization regex, which caps
  a numeric chunk at three digits [@minbpe] [@dagan2024getting].
- **Multilingual cost** [@petrov2023language]. The same content differs in encoded length by up to 15 times
  across languages, including with tokenizers built for multilingual use; character- and byte-level encodings
  still differ by more than 4 times for some pairs.
- **Superword tokens** [@liu2025superbpe]. A two-stage BPE (subwords first, then merges across whitespace)
  encodes text with up to 33% fewer tokens at a 200k vocabulary. With model size (8B), vocabulary size and
  training compute fixed, it reports +4.0% average over 30 tasks and 27% less inference compute.
- **Dynamic byte patches** [@pagnoni2025byte]. Byte Latent Transformer: a light byte encoder and decoder around
  a large Transformer over entropy-defined patches, with hashed byte n-gram embeddings (n from 3 to 8). The
  paper reports a FLOP-controlled study up to 8B parameters and 4T training bytes, parity with a 128k-vocabulary
  BPE baseline, and up to 50% fewer inference FLOPs at an average patch of 8 bytes; for scale, it measures 3.7
  and 4.4 bytes per token for the Llama 2 and Llama 3 tokenizers. The patcher needs a separate 100M-parameter
  byte model.
- **Why subwords beat raw bytes** [@gigant2026decoupling]. A preprint that simulates one subword effect at a
  time inside a 1.7B byte-level model. Reported: adding embedding capacity equal to a 35k-token table gives only
  a small gain; grouping bytes by 4 to simulate subword throughput gives a significant gain; subword boundaries
  help as a prior. The authors state the interventions ran for 50k steps, on English only, and were not combined.
- **Vocabulary size as a scaling variable** [@tao2024scaling]. Models from 33M to 3B parameters on up to 500B
  characters; the compute-optimal vocabulary is reported to grow with the compute budget, with 32K→43K at
  fixed FLOPs improving ARC-Challenge from 29.1 to 32.0 on a 3B model.

## Competing approaches

| approach | vocabulary | how it is learned | how text is segmented | lossless | main cost |
|---|---|---|---|---|---|
| Raw bytes [@gigant2026decoupling] | 256 | not learned | one token per byte | yes | longest sequences, about 4 times lower throughput than subwords |
| BPE [@sennrich2016neural] | base + merges | bottom-up, most frequent pair | replay merges in order | yes when the base covers all bytes [@minbpe] | pre-tokenization regex is hand-written |
| WordPiece [@tokenizers] | fixed list | BPE trainer in the reference library | greedy longest match per word | no (unknown token) | needs a word splitter |
| Unigram [@kudo2018subword] | pruned from a seed | top-down, EM on marginal likelihood | Viterbi, or sampling | depends on character coverage [@sentencepiece] | more hyperparameters |
| SuperBPE [@liu2025superbpe] | base + merges | BPE, then merges across whitespace | as BPE | as BPE | headline results reported at a 200k vocabulary |
| Entropy patches [@pagnoni2025byte] | none | auxiliary byte model | threshold on next-byte entropy | yes | extra model, wall-clock not at parity |

Notes on the table. SentencePiece treats characters beyond its coverage setting (default 0.9995) as unknown
unless byte fallback is enabled, and byte fallback is off by default [@sentencepiece]; the same algorithm can
therefore be lossless or lossy depending on configuration. The Unigram row's "more hyperparameters" is this
review's reading of the training procedure (seed size, η, number of EM steps), not a published comparison.

Which to choose is not decided by the algorithm name. Between BPE and Unigram, the better one depends on the
language [@ali2024tokenizer]. Two implementations of BPE give different downstream results
[@ali2024tokenizer]. Pre-tokenization, which no algorithm name mentions, has a larger measured effect than the
choice among these algorithms [@schmidt2024tokenization] [@dagan2024getting].

## Known limits and controversies

1. **Does compression explain quality?** One paper minimises token count and gets no better models
   [@schmidt2024tokenization]; another removes pre-tokenization, gets the best compression and worse code
   generation [@dagan2024getting]; a third compresses 33% more by crossing whitespace and gets *better* models
   [@liu2025superbpe]. These do not contradict each other if what matters is which boundaries tokens respect
   rather than how many tokens there are, but nobody has shown that directly. Open question.
2. **Intrinsic metrics do not rank tokenizers.** Fertility and parity [@ali2024tokenizer], corpus token count
   and Rényi efficiency [@schmidt2024tokenization] all fail as predictors in at least one controlled study.
   Fertility is also defined on whitespace-separated words [@ali2024tokenizer], which is not a usable unit for
   languages written without spaces [@liu2025superbpe].
3. **Vocabulary size.** "Larger models deserve larger vocabularies" [@tao2024scaling] sits next to three
   studies that see little or no effect: 32,768 to 49,152 [@schmidt2024tokenization], 32k to 256k on code
   [@dagan2024getting], and 33k/50k preferred for English [@ali2024tokenizer]. The ranges, model sizes and
   evaluation sets differ, so this is unresolved rather than contradictory.
4. **Bytes versus subwords.** The claim that byte patches match BPE at scale [@pagnoni2025byte] comes with the
   authors' own caveat that wall-clock speed is not at parity. The decoupling preprint attributes the subword
   advantage mostly to throughput [@gigant2026decoupling]; a patch model also shortens the sequence the large
   Transformer sees, so by this review's inference (not a published result) the two findings are compatible.
   Whether a tokenizer-free model is cheaper end to end, once the auxiliary entropy model is counted, is an open
   question.
5. **Bytes are not language-neutral.** Byte-level encodings still show length disparities above 4 times between
   languages [@petrov2023language]; a byte-level lab baseline does not remove the multilingual cost problem.
6. **Numbers.** The tokenization-direction effect is measured at inference on two closed models and narrows
   with scale [@singh2024tokenization]. Whether it matters for a model trained with a given number scheme from
   the start is not established by that paper.
7. **Special tokens are an input-validation problem.** Reference encoders refuse, by default, to encode user
   text that contains a special-token string, and require an explicit allow-list [@tiktoken] [@minbpe]. A
   tokenizer for this lab needs the same rule: control tokens must be unreachable from data.
8. **Evidence quality.** Vendor speed numbers are self-reported (`tiktoken` "3-6x faster" [@tiktoken];
   SentencePiece 27.41 MB/s against 3.78 MB/s single-threaded on its own benchmark [@sentencepiece]). One of
   the large controlled studies is English-only and notes that task selection can change its conclusions
   [@schmidt2024tokenization].

Verified to exist but not registered because of the 12-paper bound, so no claim above rests on them: ByT5
(arXiv:2105.13626), Fast WordPiece Tokenization (arXiv:2012.15524), Tokenization and the Noiseless Channel (arXiv:2306.16842), Dynamic
Chunking for End-to-End Hierarchical Sequence Modeling (arXiv:2507.07955), Fishing for Magikarp
(arXiv:2405.05417), Toward a Theory of Tokenization in LLMs (arXiv:2404.08335), and the 2021 survey Between
words and characters (arXiv:2112.10508). The original WordPiece description was not searched for.

## Experiments

Six experiments, all tier 0, specified in `backlog.toml`. They demonstrate mechanisms; each entry's
`does_not_show` states what it leaves open at frontier scale.

| id | question | grounded in |
|---|---|---|
| `tok-bpe-from-scratch` | Can the lab train its own BPE, bit-identical to a reference, fast enough to use? | [@sennrich2016neural] [@minbpe] |
| `tok-bench-domains` | Tokens per document, compression, speed and round-trip on French, English, Python, C++, Rust, mathematics, JSON, multilingual | [@dagan2024getting] |
| `tok-vocab-sweep-bpb` | Does BPE beat bytes at this scale, and is the gain throughput? | [@gigant2026decoupling] |
| `tok-digit-arithmetic` | Does digit grouping direction change learned arithmetic? | [@singh2024tokenization] |
| `tok-multilingual-parity` | What does an English-only vocabulary cost on French? | [@ali2024tokenizer] [@petrov2023language] |
| `tok-noise-robustness` | Are byte models more robust to character noise? | [@pagnoni2025byte] |

Order: `tok-bpe-from-scratch` first (the others need the tokenizer), then `tok-bench-domains`, then
`tok-vocab-sweep-bpb`, whose checkpoints `tok-noise-robustness` reuses. Two mechanisms were left out of the
backlog because of the six-experiment bound: superword merges [@liu2025superbpe] and entropy patching with the
existing byte model as the entropy model [@pagnoni2025byte].

## Reference implementations

- `src/llmlab/tokenizers/byte.py` — the lab's byte tokenizer, the `c = 1` baseline for every metric here.
- [@minbpe] — byte-level BPE in a few short files: a basic trainer, a regex pre-tokenized trainer, and a wrapper
  that reproduces GPT-4 tokenization exactly. Parity oracle for `tok-bpe-from-scratch`.
- [@sentencepiece] — C++ Unigram and BPE trainers; a single model file carries normalization, vocabulary and
  segmentation, so results are identical across runtimes.
- [@tokenizers] — Rust BPE, WordPiece and Unigram; the WordPiece source read for this review lives under
  `tokenizers/tk-train/src/trainers/wordpiece.rs` and `tokenizers/tk-encode/src/models/wordpiece/mod.rs`.
- [@tiktoken] — encoder for fixed published vocabularies (`cl100k_base`, `o200k_base`), used as an external
  reference point; it also ships an educational submodule.

## Metrics

| metric | definition | use | caveat |
|---|---|---|---|
| Bytes per token | `B / T` | sequence length, context budget, cost | not a quality metric [@schmidt2024tokenization] |
| Normalized sequence length | token count relative to a reference tokenizer [@dagan2024getting] | compare tokenizers on one corpus | depends on the reference |
| Fertility | tokens per whitespace word [@ali2024tokenizer] | comparison with published tables | undefined without spaces |
| Parity | token-count ratio on parallel text [@ali2024tokenizer] | multilingual cost | not predictive of quality [@ali2024tokenizer] |
| Round-trip rate | share of documents with `decode(encode(x)) == x` | correctness, must be 100% | — |
| Encode and train speed | MB/s, single thread, same machine | engineering cost | vendor numbers are not comparable across machines |
| Robustness | change in token count and BPB under character noise | a byte-patch model is reported more robust than a token model [@pagnoni2025byte] | synthetic noise only |
| Bits per byte | `L_token / (ln 2 · c)` on held-out text | the only cross-tokenizer training metric | compare at equal bytes *and* at equal tokens |
| Downstream task score | task accuracy of the trained model | the only quality metric the literature trusts | out of reach at tier 0 |

Baselines: the byte tokenizer for intrinsic metrics; the 0.85 M-parameter byte-level GPT at 2.616 bits per byte
(one seed, 1.1 MB corpus) for training metrics.

## Skills required

- Unicode and UTF-8 (normalization forms, code points versus bytes, invalid sequences), regular expressions with
  Unicode classes.
- Algorithms and data structures: incremental pair counting with a priority queue, tries and longest-match
  automata, lattices with Viterbi and forward–backward for the unigram model, EM.
- Information theory: entropy, cross-entropy, bits per byte, and why per-token loss is not comparable across
  vocabularies.
- Systems: a compiled language (Rust or C++) for a trainer that scales past a few megabytes; benchmarking
  discipline (single thread, pinned corpus, repeated runs).
- Experimental method: matched-budget comparisons (equal bytes versus equal tokens), multiple seeds, paired
  statistics.
- Security mindset for special tokens and untrusted input.

## Compute and cost

All numbers below are estimates; none has been measured for these experiments. Everything runs on tier 0 (Apple
M5 Max, 64 GB, MPS) at 0 USD, electricity ignored.

**Measured anchors.** The byte-level GPT processed 16,384,000 tokens in 37.634 s, i.e. 435,356 tokens/s, with
854,272 parameters. The reference naive BPE trainer reports about 25 s to train two tokenizers of 256 merges
each on a 185,768-byte file on an M1 laptop [@minbpe]: `25 / (2 × 256 × 185,768) = 2.63e-7` s per byte per
merge, in pure Python.

**Naive BPE training cost** scales as corpus bytes × merges, which bounds what a naive trainer can do:

| corpus | vocabulary | merges | estimate |
|---|---|---|---|
| 1.115 MB | 4,096 | 3,840 | `2.63e-7 × 1.115e6 × 3,840` ≈ 1,126 s ≈ 0.31 h |
| 5 MB | 8,192 | 7,936 | ≈ 10,400 s ≈ 2.9 h |
| 100 MB | 8,192 | 7,936 | ≈ 209,000 s ≈ 58 h |

This overestimates (the sequence shrinks as merges accumulate, and the M5 is faster than the M1), but the last
row is why `tok-bpe-from-scratch` requires an incremental trainer and why larger corpora use the compiled
libraries. `memory_gb` values are allowances, not measurements.

**Per experiment.** In `backlog.toml`, `tokens` means bytes of text processed for tokenizer-only experiments and
training token positions for model experiments.

- `tok-bpe-from-scratch`: 0.31 h for the naive reference run above, rounded up to 0.5 h.
- `tok-bench-domains`: 8 slices × 8 MB = 64 MB. Encoding with 10 tokenizer configurations is 640 MB; at the
  slowest published single-thread rate of 3.66 MB/s [@sentencepiece] that is 175 s. Library training time is
  unknown; 0.5 h is the allowance.
- `tok-vocab-sweep-bpb`: one run is 4,000 steps × 64 × 256 = 65,536,000 token positions. 6 vocabularies × 2
  arms × 3 seeds = 36 runs, at most 2,359,296,000 positions (equal-byte runs are shorter). At 435,356 tokens/s
  that is 5,419 s ≈ 1.5 h. A larger output layer slows each step: counting matrix weights only,
  `(786,432 + 128 × 8,192) / (786,432 + 128 × 256) = 2.24` at vocabulary 8,192, hence the 3.5 h bound
  (1.5 × 2.24 = 3.4). Assuming about 4 bytes per token, the figure `tiktoken` gives for its own much larger
  vocabularies [@tiktoken] and therefore an upper bound here, an equal-token run at vocabulary 8,192 reads at
  most 65.5 M × 4 ≈ 262 MB, about 2.6 passes over a 100 MB corpus; the 1.1 MB corpus of the smoke run is too
  small for this sweep.
- `tok-digit-arithmetic`: vocabulary ≈ 1,120 (1,000 + 100 + 10 number tokens plus symbols), so
  `821,504 + 128 × 1,120 = 964,864` parameters. 3 schemes × 3 seeds × 32,768,000 positions = 294,912,000;
  at 435,356 tokens/s ≈ 677 s ≈ 0.19 h, bound 0.3 h.
- `tok-multilingual-parity`: tokenizer-only on 20 MB; 0.2 h allowance.
- `tok-noise-robustness`: 2 models × 3 seeds × 65,536,000 = 393,216,000 positions ≈ 903 s ≈ 0.25 h, bound
  0.4 h; less if the sweep's checkpoints are reused.

Total: under 6 hours of tier-0 compute.

**What tier 0 cannot do.** The studies that settle tokenizer questions train many models per comparison: 24
models at 2.6B parameters on about 52B tokens each [@ali2024tokenizer], 64 models from 350M to 2.4B
[@schmidt2024tokenization], 8B-parameter models [@liu2025superbpe], and up to 8B parameters on 4T bytes
[@pagnoni2025byte]. None of that is reachable on tiers 0 to 2. The cheapest published design is the decoupling
preprint, which reports about 160 GPU-hours per 1.7B run [@gigant2026decoupling]; at an *assumed* rate of 5 USD
per GPU-hour (an assumption of this document, not a sourced price) that is about 800 USD per run, tier 3. The
lab's tier-0 results therefore support statements about mechanisms and about cost metrics, and no statement
about which tokenizer a frontier model should use.
