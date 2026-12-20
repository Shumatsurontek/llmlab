# Axis 01 — Pretraining data

State of the art on building an LLM pretraining corpus: extraction and cleaning, exact and near-duplicate
removal, quality filtering, mixtures, ordering, synthetic data, benchmark contamination, documentation, and
how many tokens a compute budget should buy.

References are **unverified** until `scripts/verify-refs` resolves them. Three cited keys are owned by axis 05
(`research/axes/05-scaling-laws/papers.toml`), not by this axis: `hoffmann2022training`, `kaplan2020scaling`
and `muennighoff2023scaling`.

## Foundations

**Documents as shingle sets.** A document is reduced to a canonical token sequence, and $S(D, w)$ is the set
of its contiguous $w$-token subsequences (shingles). Two measures are defined on these sets
[@broder1997resemblance]:

$$r_w(A,B) = \frac{|S(A,w) \cap S(B,w)|}{|S(A,w) \cup S(B,w)|}, \qquad
c_w(A,B) = \frac{|S(A,w) \cap S(B,w)|}{|S(A,w)|}.$$

Resemblance $r_w$ is the Jaccard index of the shingle sets and $1 - r_w$ is a metric; containment $c_w$ is
asymmetric and answers "is A roughly inside B" [@broder1997resemblance]. Shingle size is a trade-off: small
$w$ cannot tell a document from a permutation of it, large $w$ is over-sensitive because one changed token
alters $w$ shingles [@broder1997resemblance].

**Min-wise sketches.** For a permutation $\pi$ of the shingle universe drawn uniformly at random, the smallest
element of $\pi(S(A) \cup S(B))$ belongs to both sets with probability exactly $r_w(A,B)$, so

$$\Pr\big[\min \pi(S(A)) = \min \pi(S(B))\big] = r_w(A,B).$$

Broder's sketch keeps the $s$ smallest permuted shingles of each document (fixed size, resemblance only) or
the shingles whose fingerprint is $0 \bmod m$ (size grows with the document, gives containment too), and both
yield unbiased estimates [@broder1997resemblance]. Corpus pipelines use the variant with $k$ hash functions
and one minimum per function [@penedo2024fineweb] [@datasketch]. Under the idealisation that the
$k$ functions are independent, each match is a Bernoulli($r$) trial, so the estimate $\hat r$ (fraction of
matching minima) is unbiased with $\mathrm{Var}(\hat r) = r(1-r)/k$. This variance is our derivation, not a
quoted result; `data-minhash-lsh-parity` tests it.

**Locality-sensitive banding.** Comparing all pairs is quadratic. The $k$ minima are split into $b$ bands of
$r$ rows and two documents become a candidate pair when they agree on every row of at least one band. With
Jaccard similarity $s$,

$$P_{\text{candidate}}(s) = 1 - (1 - s^{r})^{b}.$$

FineWeb uses $k = 112$, $b = 14$, $r = 8$ over word 5-grams and reports $P = 56\%, 77\%, 92\%, 98.8\%$ at
$s = 0.70, 0.75, 0.80, 0.85$ [@penedo2024fineweb]. Lee et al. use $k = 9000$ with bands of 20 rows and 450
bands over 5-grams (they write the formula with the letters $b$ and $r$ swapped), then verify candidates
exactly [@lee2021deduplicating]. Solving $P = 0.5$ gives $s = 0.685$ for the FineWeb setting and $s = 0.723$
for the Lee setting (our arithmetic): the band shape, not a named threshold, decides what is removed.

**Exact substring duplication.** Concatenate the corpus into one sequence, build a suffix array, and scan
adjacent suffixes for shared prefixes of at least $k = 50$ BPE tokens; this finds duplicated spans inside
otherwise different documents, which document-level sketches miss [@lee2021deduplicating].

**Curation as constrained selection.** With model, optimiser and training-token budget $T$ held fixed, a
pipeline $f$ maps a pool $\mathcal{P}$ to a training set and is scored by downstream evaluation of the model
trained on $T$ tokens of $f(\mathcal{P})$. DataComp-LM fixes $T = 20 \times \text{parameters} \times m$ for a
multiplier $m$, from 412M parameters / 8.2B tokens up to 6.9B parameters / 276B tokens
[@li2024datacomp]. Every experiment in this axis uses the same fixed-budget design.

**Mixtures.** For $k$ domains $D_1..D_k$ with weights $\alpha$ on the simplex, DoReMi solves

$$\min_\theta \max_{\alpha \in \Delta^k} \sum_{i=1}^{k} \alpha_i
\left[ \frac{1}{\sum_{x \in D_i} |x|} \sum_{x \in D_i} \big(\ell_\theta(x) - \ell_{\text{ref}}(x)\big) \right],$$

where $\ell_\theta = -\log p_\theta$ is the proxy model's loss, $\ell_{\text{ref}}$ that of a reference model
trained on default weights, and $|x|$ the token count. The weights follow an exponentiated-gradient step on
the clipped per-domain excess loss $\lambda_t$, $\alpha'_t = \alpha_{t-1} \exp(\eta \lambda_t)$, renormalised
and smoothed with the uniform distribution $u$ as $\alpha_t = (1-c)\,\alpha'_t / \lVert \alpha'_t \rVert_1 + c\,u$;
the returned mixture is the average of $\alpha_t$ over training [@xie2023doremi].

**Value of repeated tokens.** The compute-optimal loss form $L(N, D) = A/N^{\alpha} + B/D^{\beta} + E$
[@hoffmann2022training] assumes every token is new. With $U_D$ unique tokens repeated for $R_D$
extra epochs, Muennighoff et al. replace $D$ by an effective amount

$$D' = U_D + U_D\, R_D^{*} \left(1 - e^{-R_D / R_D^{*}}\right),$$

with a symmetric formula for parameters, and fit $R_D^{*} \approx 15.4$ [@muennighoff2023scaling]. Each
repeated epoch is worth less than the previous one and total value saturates at $U_D (1 + R_D^{*})$.

**Ordering.** A curriculum presents examples in a meaningful order of gradually increasing complexity rather
than at random; Bengio et al. frame it as a continuation method for non-convex optimisation
[@bengio2009curriculum].

## Founding papers

- **Sketching and near-duplicates.** Broder defines resemblance, containment and the min-wise sketch, and
  reports clustering over 30 million AltaVista web documents (150 GB) at 50% resemblance: 3.6 million
  clusters holding 12.3 million documents, of which 2.1 million clusters were exact duplicates
  [@broder1997resemblance].
- **Deduplication for language models.** Lee et al. apply suffix-array exact-substring matching and MinHash
  near-duplicate detection to standard LM corpora. Near-duplicates are 3.04% of C4 training examples and
  13.63% of RealNews; 4.60% of C4 validation examples and 14.35% of RealNews validation examples have a
  near-duplicate in the training set; one 61-word sentence occurs more than 60,000 times in C4. Deduplicated
  training cuts memorised tokens in unprompted samples about tenfold (1.926% to 0.189% with NearDup, one
  epoch) with perplexity no worse [@lee2021deduplicating].
- **Curriculum.** Easy-to-hard ordering is formalised and reported to improve generalisation in the paper's
  set-ups; the effects on convergence speed and on the quality of the minimum reached are stated as
  hypotheses [@bengio2009curriculum].
- **Documentation.** Datasheets ask every dataset to ship a standard document covering motivation,
  composition, collection process and recommended uses [@gebru2018datasheets].

## Recent advances

- **A documented web pipeline, ablated step by step.** FineWeb (15T tokens from 96 Common Crawl snapshots)
  extracts text with trafilatura, keeps English at fastText score ≥ 0.65, applies MassiveText quality and
  repetition filters, the C4 filters except terminal punctuation (which alone would remove about 30% of
  tokens), then three custom line-level filters that together remove about 22% of tokens. Each choice is
  justified by training a 1.71B-parameter model on about 28B tokens [@penedo2024fineweb].
- **Dedup scope matters more than dedup method.** MinHash applied globally across the 96 snapshots left
  about 4T tokens and models barely better than no dedup; applied per snapshot it left about 20T tokens and
  matched the RefinedWeb baseline. FineWeb therefore deduplicates per snapshot [@penedo2024fineweb].
- **Model-based quality filtering.** FineWeb-Edu (1.3T tokens) scores pages with a linear head on frozen
  embeddings, trained on 410,000 Llama-3-70B-Instruct annotations on a 0–5 scale, kept at score ≥ 3 (F1 82%
  on validation); scoring the corpus cost 6,000 H100 GPU hours [@penedo2024fineweb]. DataComp-LM compares
  filters at fixed budget (1B-1x scale, Core score): a fastText classifier whose positives are instruction data
  and high-scoring ELI5 posts 30.2, top-k average logits 29.2, perplexity filtering 29.0, AskLLM 28.6, semantic dedup 27.1,
  PageRank 26.1; the baseline keeps the top 10% of documents [@li2024datacomp].
- **Curation as a benchmark.** DataComp-LM releases a 240T-token Common Crawl pool, fixed training recipes
  and 53 evaluations; its baseline dataset trains a 7B model to about 64% 5-shot MMLU on 2.6T tokens in the
  arXiv version, 6.6 points above MAP-Neo with 40% less compute [@li2024datacomp].
- **Multilingual.** FineWeb2 re-derives every stage per language for 1,868 language-script pairs: GlotLID
  with a per-language confidence threshold $\max\{0.3, \min\{0.9, \mathrm{Med}(X) - \sigma(X)\}\}$, filter
  thresholds computed from per-language reference statistics, language-specific word tokenizers, and global
  MinHash per language that records each cluster's size. "Rehydration" then upsamples documents by cluster
  size; quality against cluster size is U-shaped (never-repeated and heavily repeated documents are both
  worse) [@penedo2025fineweb2].
- **Mixture optimisation without a downstream task.** DoReMi tunes weights with a 280M proxy for an 8B model;
  on The Pile it improves average few-shot accuracy by 6.5 points and reaches baseline accuracy in 2.6x fewer
  steps, lowering perplexity even on down-weighted domains [@xie2023doremi].
- **Repetition and scarce data.** Over 400 runs up to 9B parameters and 900B tokens: up to 4 epochs changes
  loss negligibly against unique data, returns fall quickly past roughly 16 epochs; filling up to 50% of the
  data with code did not hurt natural-language tasks; perplexity filtering helped
  [@muennighoff2023scaling].
- **Controlled evidence on filters, age and domains.** Across 28 pretrained 1.5B-parameter models, a time gap
  between pretraining and evaluation data degrades performance and fine-tuning does not fully recover it;
  quality and toxicity filtering trade standard-benchmark performance against the risk of toxic generation;
  and heterogeneous sources such as books and web text are broadly beneficial [@longpre2023pretrainer].
- **Synthetic corpora.** TinyStories, generated by GPT-3.5 and GPT-4 with a small-child vocabulary, lets
  models below 10M parameters, or with a single transformer block, write fluent multi-paragraph stories,
  where roughly 125M-parameter models trained on general text rarely stay coherent [@eldan2023tinystories].
- **Contamination detection from the model side.** Prompt a model with dataset name, split and the start of
  an instance ("guided instruction") and compare its completion with the reference against a prompt without
  that metadata; partition-level decisions agree with human labels in 92%–100% of cases across seven
  datasets, and GPT-4 is found contaminated with AG News, WNLI and XSum [@golchin2023time].

## Competing approaches

| Question | Option A | Option B | What the evidence says |
|---|---|---|---|
| Near-duplicate decision | LSH collision alone decides [@penedo2024fineweb] | LSH proposes, exact Jaccard > 0.8 then edit similarity > 0.8 decides [@lee2021deduplicating] | A is one pass and cheap; B removes the band-shape false positives at the cost of a pairwise step. No shared benchmark compares them at scale. |
| Dedup granularity | Document sketches (MinHash) | Substring (suffix array, ≥ 50 tokens) or Bloom filter over paragraphs [@lee2021deduplicating] [@li2024datacomp] | They remove different things: 3.04% of C4 examples by NearDup against 7.18% of C4 tokens by ExactSubstr [@lee2021deduplicating]. |
| Dedup scope | Global | Per crawl snapshot | Global kept about 4T tokens against about 20T per snapshot, for no gain, in FineWeb [@penedo2024fineweb]; FineWeb2 goes global per language but re-weights by cluster size [@penedo2025fineweb2]. |
| Quality filter | Hand-written heuristics (C4, Gopher, line statistics) [@penedo2024fineweb] | Learned scorer (fastText, LLM-distilled regressor, perplexity) [@li2024datacomp] [@penedo2024fineweb] | Learned filters win at fixed budget in DataComp-LM, and keep roughly a tenth of the pool [@li2024datacomp]. |
| Mixture | Hand-set or downstream-tuned weights | Proxy-model minimax (DoReMi) [@xie2023doremi] | DoReMi matched downstream-tuned weights on GLaM [@xie2023doremi], but adding sources to an already filtered pool lowered the DataComp-LM Core score from 31.1 to 29.9 [@li2024datacomp]. |
| Too little data | More epochs [@muennighoff2023scaling] | Add another modality such as code [@muennighoff2023scaling], or synthesise [@eldan2023tinystories] | Up to 4 epochs is nearly free; the rest depends on the target distribution. |
| Contamination check | Corpus-side overlap between train and eval [@lee2021deduplicating] | Model-side completion test [@golchin2023time] | Corpus-side needs the corpus; model-side needs verbatim recall. |

## Known limits and controversies

- **Does deduplication help the model at all?** Lee et al. find less memorisation and equal or better
  perplexity [@lee2021deduplicating]; FineWeb finds global dedup removes most of the corpus for little gain
  [@penedo2024fineweb]; Muennighoff et al. report that deduplication does not help downstream performance
  [@muennighoff2023scaling]; FineWeb2 finds duplicate count carries quality signal worth upsampling on
  [@penedo2025fineweb2]. The studies differ in corpus, scale and metric, so they are not directly
  contradictory, but "always deduplicate harder" is not supported.
- **Perplexity on duplicated validation data is inflated.** On LM1B, Transformer-XL scores 10.11 on
  validation examples that have a training duplicate against 23.58 on unique ones [@lee2021deduplicating]:
  any loss-based comparison of data pipelines must deduplicate train against validation first.
- **Human judgement of quality is a weak guide.** DataComp-LM reports that human quality judgements have
  limited value for identifying good training data, and its best classifier's positive set is instruction
  data and ELI5 posts rather than anything labelled "high quality" [@li2024datacomp]. What the filters actually
  select for is an open question.
- **No filter is free.** Longpre et al. conclude that no single filtering approach fits all cases and that a
  filter's effect cannot be predicted from the domain characteristics of the text [@longpre2023pretrainer].
- **Filter comparisons are benchmark-relative.** FineWeb selects filters on eight benchmarks, the large
  ones truncated to 1,000 samples [@penedo2024fineweb]; DataComp-LM on its own suites [@li2024datacomp]. Whether
  the ranking of filters transfers to generation quality, long-tail knowledge or other languages is open.
- **DoReMi is sensitive to its proxy.** A 1B proxy did worse than the 280M one and produced different
  weights; the reference model changes the result; domains defined by provenance give only coarse control
  [@xie2023doremi].
- **Model collapse.** Recursively training on model-generated data loses the tails of the original
  distribution, shown for GMMs, VAEs and LLMs [@shumailov2023curse]. Yet a fully synthetic corpus trains
  useful small models [@eldan2023tinystories]. Open question: how much the collapse result depends on
  synthetic data *replacing* real data rather than accumulating beside it; we have not opened a source for
  the counter-position and cite none.
- **Model-side contamination tests detect verbatim recall.** The guided-instruction test flags near-exact
  completions [@golchin2023time]; whether paraphrased or translated leakage is detectable this way is open.
- **Low-resource "web" data is not web data.** About 70% of FineWeb2 language-script pairs have more than
  half their documents from Bible or Wikipedia domains [@penedo2025fineweb2].
- **Provenance is thin in practice.** FineWeb is released under ODC-By and remains subject to Common Crawl's
  terms of use [@penedo2024fineweb]; the DataComp-LM repository states an MIT licence for code and no
  licence for the data in its README [@dclm]. A datasheet [@gebru2018datasheets] documents but does not
  resolve the rights of the underlying pages.
- **Unverified leads.** Several 2025–2026 preprints report corpora that beat FineWeb-Edu or DCLM-Baseline at
  equal budget. We saw them only in search results, did not open them, and cite none.
- **Curriculum for LLM pretraining.** We found no source in this review establishing that example ordering
  helps large-scale LM pretraining; treat it as open, not as a known technique.

## Experiments

Six proposals are in `backlog.toml`, all tier 0, all at a fixed training budget so that only the data varies.

| id | Mechanism | Runs |
|---|---|---|
| `data-minhash-lsh-parity` | From-scratch MinHash-LSH reproduces the closed-form S-curve and estimator variance | none (CPU) |
| `data-dedup-fixed-budget` | Exact vs near-duplicate removal: recall, loss and memorisation on injected duplicates | 3 arms × 3 seeds |
| `data-quality-filter-ablation` | Heuristic vs learned filter against known noise, and loss recovered | 5 arms × 3 seeds |
| `data-mixture-doremi` | DoReMi weights from a small proxy, stability and per-domain loss | 2 proxy-size + 6 main |
| `data-contamination-overlap` | Planted eval documents: loss gap vs copies, overlap scan vs span length | 3 seeds |
| `data-repeat-epochs` | Value of repeated data at fixed compute, fit of $R_D^{*}$ | 4 arms × 3 seeds |

Together they cover steps 2–6 of the brief's pipeline (clean, deduplicate, score, build distributions,
measure their effect). Step 1, collecting several open sources with recorded licence and checksum, is a
prerequisite of `data-mixture-doremi` and produces the datasheet.

Not in the backlog because of the six-experiment bound: a curriculum-ordering experiment, a recursive
synthetic-data (collapse) experiment, a multilingual threshold-adaptation experiment, and any tier 1+ ablation
on real Common Crawl data.

## Reference implementations

- [@datatrove] — the library FineWeb was built with: readers, extractors, filters, MinHash / sentence /
  exact-substring dedup blocks, local, Slurm and Ray executors, and `examples/fineweb.py`, described as a full
  reproduction of FineWeb. Apache-2.0.
- [@dclm] — Ray processing pipeline driven by YAML, Rust fuzzy dedup (the Bloom-filter method used for
  DCLM-Baseline), tokenize-shuffle, training and evaluation configs. MIT for the code.
- [@datasketch] — MinHash and MinHash-LSH in Python; the parity target of `data-minhash-lsh-parity`. MIT.
- [@text-dedup] — MinHash-LSH, SimHash, suffix-array and Bloom-filter dedup in one package, with a labelled
  benchmark on which its MinHash reports precision 0.9587 and recall 0.9416 on the duplicate class.
  Apache-2.0. Its suffix-array path calls Google's `deduplicate-text-datasets` code, the original
  implementation of ExactSubstr, whose repository is archived.

## Metrics

Pipeline metrics (no model needed):
- Retained fraction per stage, in documents and in bytes; reported per source.
- Duplicate rate; recall and precision of dedup against injected or labelled duplicates; empirical candidate
  rate against $1-(1-s^r)^b$.
- Filter precision, recall and F1 against a labelled or synthetic-noise set.
- Train-to-eval overlap: share of evaluation documents with a near-duplicate or a shared span of at least
  $n$ tokens in the training set [@lee2021deduplicating].

Model metrics (fixed budget, at least 3 seeds, report mean and range):
- Held-out loss in nats per token at equal training tokens, on a validation set deduplicated against train.
- Memorisation: share of unprompted samples containing a long verbatim training span
  [@lee2021deduplicating].
- Per-domain held-out loss for mixtures [@xie2023doremi].
- Fitted $R_D^{*}$ for repetition [@muennighoff2023scaling].
- Contamination: loss gap between planted and matched control documents.

Documentation metric: a datasheet per corpus [@gebru2018datasheets] with source URL, licence as stated by the
source, checksum, retained fraction per stage, and the share of synthetic text.

A difference smaller than the seed-to-seed range is reported as no difference.

## Skills required

- Probability of hashing: min-wise independence, binomial estimators, LSH amplification curves.
- String algorithms: suffix arrays, rolling fingerprints, Bloom filters.
- Text extraction and normalisation: HTML to text, Unicode normalisation, language identification.
- Out-of-core data engineering: sharded map-reduce over files, deterministic shuffles, checksummed artefacts.
- Small classifiers: bag-of-n-grams linear models, calibration, threshold selection against a labelled set.
- Experimental design: fixed-budget ablations, seeds, paired comparisons, leakage control between splits.
- Robust optimisation basics for DoReMi: Group DRO and exponentiated-gradient updates.
- Licences and provenance: reading dataset terms, recording them, knowing what a datasheet does not settle.

## Compute and cost

All numbers below are **estimates**. The only measured input is this lab's smoke run
`experiments/core-byte-gpt-smoke/results.json`: 854,272 parameters, context 256, batch 64, 435,356 tokens/s
on MPS.

**Throughput.** With the rule of thumb of about $6ND$ training FLOPs for $N$ parameters and $D$ tokens
[@kaplan2020scaling], the smoke run corresponds to $6 \times 854{,}272 \times 435{,}356 \approx
2.2 \times 10^{12}$ effective FLOP/s. We plan with $2.0 \times 10^{12}$. This extrapolates one short run of a
much smaller model and is the weakest number in this document.

**Standard model.** Byte-level (the only tokenizer the lab supports today), `d_model` 256, 6 layers, 8 heads,
MLP ratio 4, context 512, no biases, tied embeddings. From `src/llmlab/models/gpt.py`:
$12 d^2 L + 4dL + 2d + Vd + Td = 4{,}718{,}592 + 6{,}144 + 512 + 65{,}536 + 131{,}072 = 4{,}921{,}856$
parameters (the same formula gives exactly the smoke run's 854,272).

**Tokens per second.** $2.0 \times 10^{12} / (6 \times 4{,}921{,}856) \approx 67{,}700$ tokens/s; derated to
**50,000 tokens/s** for the doubled context (attention is quadratic in context and not counted by $6ND$) and
evaluation overhead. The derating factor is an assumption.

**Per run.** 50M bytes at batch 32 × context 512 = 16,384 tokens/step → 3,052 steps → 1,000 s ≈ 0.28 h.

**Memory.** Weights, gradients and two Adam moments: $4.92\text{M} \times 16$ bytes ≈ 79 MB. Activations kept
for the backward pass, per block: about 16 tensors of batch × context × width (17 MB each) plus about 3
attention-shaped tensors of batch × heads × context² (268 MB each) ≈ 1.07 GB; six blocks ≈ 6.4 GB. Budgeted
at 8 GB. The tensor counts are rough.

| id | Training tokens | Arithmetic | Wall (h) | Memory (GB) | Cost |
|---|---|---|---|---|---|
| `data-minhash-lsh-parity` | 0 | CPU only; 20,000 set pairs × 112 hashes; signatures 896 B each | 0.2 | 1 | $0 |
| `data-dedup-fixed-budget` | 450M | 9 runs × 50M ÷ 50k/s = 2.5 h, +10% eval and sampling | 2.8 | 8 | $0 |
| `data-quality-filter-ablation` | 750M | 15 runs × 50M ÷ 50k/s = 4.2 h, +10% | 4.6 | 8 | $0 |
| `data-mixture-doremi` | 340M | 6 × 50M ÷ 50k/s = 1.7 h; 2 × 20M at the smoke model ≈ 92 s; +10% | 1.9 | 8 | $0 |
| `data-contamination-overlap` | 150M | 3 runs × 50M ÷ 50k/s = 0.83 h, +10% | 0.9 | 8 | $0 |
| `data-repeat-epochs` | 600M | 12 runs × 50M ÷ 50k/s = 3.3 h, +10% | 3.7 | 8 | $0 |

Total ≈ 14.1 accelerator-hours on tier 0, $0 (electricity not counted). In `backlog.toml`, `tokens` is the
sum over all runs of the experiment and `parameters` is the largest model trained. The first run of each
experiment records `tokens_per_second`; if it is below 50,000 the wall estimates scale inversely and must be
restated before the remaining runs.

**Sketch storage.** 112 hashes × 8 bytes = 896 bytes per document: 0.9 GB per million documents, about
4.5 TB for the 5 billion documents of FineWeb2 [@penedo2025fineweb2] before any compression.

**Why real-web ablations are not tier 0.** The smallest DataComp-LM scale is 412M parameters on 8.2B tokens
[@li2024datacomp]: $6 \times 4.12 \times 10^{8} \times 8.2 \times 10^{9} \approx 2.0 \times 10^{19}$ FLOPs per
arm, i.e. about 117 days at this machine's $2.0 \times 10^{12}$ FLOP/s. Under the **assumption** of
$10^{14}$ effective FLOP/s for one data-centre GPU and an **assumed** rate of $2 per GPU-hour (neither is a
sourced figure), one arm is about 56 GPU-hours ≈ $113; a single FineWeb-style ablation (1.71B parameters,
28B tokens [@penedo2024fineweb], $2.9 \times 10^{20}$ FLOPs) is about 800 GPU-hours ≈ $1,600; and the 6,000
H100-hours FineWeb reports for scoring its corpus with the educational classifier [@penedo2024fineweb] would
be ≈ $12,000 at the same assumed rate. These are tier 2–3 and need a human to launch.

**What tier 0 cannot show.** These runs demonstrate mechanisms on a 4.9M-parameter byte-level model and tens
of megabytes of text. They do not reproduce, confirm or refute any result obtained at 1B+ parameters and
tens of billions of tokens.
