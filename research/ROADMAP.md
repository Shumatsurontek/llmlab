# Roadmap

Weeks 1 to 4 are planned in detail. Months 2 to 6 are milestones, replanned at the end of each month from
what the runs showed. A week-by-week plan for a year, written before the first experiment, would be fiction.

## Status on 2026-12-20, after the first day of runs

The first run of each of weeks 1 to 4 was executed on the first day, at reduced size where noted. Each
directory under `experiments/` holds the hypothesis written before the run, the result and its limits.

| planned | executed as | outcome |
|---|---|---|
| week 1, `core-throughput-ladder` | same | `tokens/s ~ 1.5e12 / parameters` from 25M parameters up; smaller models are slower than that rule. 85M parameters: 64M tokens per hour, 15.8 GiB |
| week 1, `core-seed-determinism` | `core-noise-floor` | same seed: 0.003 nats; across seeds: 0.014. A difference of 3-seed means below 0.023 nats is noise |
| week 2, BPE in the core | `src/llmlab/tokenizers/bpe.py` | parity with a rescan-per-merge reference; no comparison with an external tokenizer yet |
| week 2, `opt-adamw-weak-baseline` | same | the lab's default was 0.28 nats worse than the best cell. New baseline: learning rate 6e-3, weight decay 0.3; the optimum is at the edge of the grid |
| month 2, `tok-vocab-sweep-bpb` | `tok-vocab-small-corpus`, 1 MB, 2 seeds | BPE is 10 % better per byte at equal tokens and equal within noise at equal bytes: it buys compute, not modelling |
| week 3, `data-minhash-lsh-parity` | same, plus `data-minhash-mixed-ids` | closed forms hold on random ids; on consecutive ids the detector misses more than half the pairs, fixed by mixing ids first |
| week 4, `arch-position-extrapolation` | `arch-rope-vs-learned`, 2 arms | rotary positions gain 0.049 nats at trained length and lose 1.29 bits per byte past it |
| same entry, ALiBi arm | `arch-alibi-extrapolation` | no readable gain at trained length (0.004 nats); 0.018 bits per byte better on windows four times longer; 7 % slower. Sinusoidal arm not run |
| follow-up to the baseline | `opt-adamw-grid-extension` | learning rate bracketed (2e-2 is 0.03 to 0.15 nats worse); weight decay not readably bracketed; the baseline stays at 6e-3 and 0.3 |
| follow-up to the noise floor | `core-repeat-spread-tuned` | equal-seed repeats: usually within 0.004 nats, 0.012 in the worst recorded case; one sweep's values fall outside the repeats for a reason not found |

Second pass, same day: the instrument was fixed (a 100 MB corpus pinned on the Hugging Face Hub, evaluation
on fixed regions of the validation split, sampling for the GPT), then the rest of weeks 1 to 4 and the
first month-2 entries were run. Sizes are reduced where noted; each README says what was cut.

| planned | executed as | outcome |
|---|---|---|
| larger corpus | `core-fineweb-baseline`, 9 runs | 1.6226 nats per byte at 0.85M parameters and 16M bytes, seed stdev 0.0033 (four times tighter than on the 1 MB corpus); the old default rate is 0.40 worse; context 128 is not worse than 256 |
| week 1, sampling | `src/llmlab/sample.py` | temperature and top-k, bounded, greedy equals argmax |
| week 2, `tok-bpe-from-scratch` | same, encoder only | identical merges between the core trainer and an incremental one (3,840 of 3,840), identical ids to an external encoder; the incremental trainer is 16 times faster than the core's. The external trainer comparison was not run: the pinned `tokenizers` release has no trainer |
| week 3, `scale-fit-procedure-replication` | same | exponent 0.5139 against the published 0.5126 with the summed and converged fit; 0.4495 with the averaged fit at default settings |
| week 3, `data-dedup-fixed-budget` | 0.85M parameters, 33M bytes | exact hashing removes nothing; MinHash recall 0.38 at the published 14 x 8 shape and 0.99 at 28 x 4; at equal bytes deduplication gains 0.0215 nats on held-out text; no verbatim 50-byte span in 768 samples, so memorisation is undecided |
| week 4, sinusoidal arm | `arch-sinusoidal-extrapolation` | 0.095 nats worse than learned positions at trained length when scaled to the embedding, 0.71 worse unscaled; no extrapolation (+2.3 bits per byte at 1,024) |
| week 4, `arch-kv-sharing-cache` | 4 arms, 3 seeds | grouped and single key-value heads are 0.020 to 0.022 nats behind multi-head, under the 0.023 threshold; the latent arm is 0.072 ahead but carries a rotary key; decode latency was measured under load and is not usable |
| week 4, `opt-family-equal-budget` | 5 arms, 40 runs | SGD 0.56 nats behind AdamW, Adafactor 0.29 behind, Lion 0.09 behind with its optimum not bracketed, Muon with AdamW 0.034 ahead at 0.91 of the throughput |
| month 2, `opt-warmup-beta2-schedule` | 12 cells, 3 seeds | skipping warmup costs 0.44 to 0.86 nats, at the tuned rate too; 10 steps are not enough, 100 and 300 are equal; beta2 0.999 against 0.95 is not readable (0.013) |
| month 2, `data-quality-filter-ablation` | 0.85M parameters, 16M bytes | a heuristic filter (F1 0.78) and a classifier (0.80) each miss one noise type, their union reaches 0.96; 40 % of injected noise costs 0.040 nats; how much each filter recovers is undecided |
| month 2, `tok-digit-arithmetic` | 9 runs, 1,500 steps | exact match stays under 1 % in every arm, so the backlog's hypotheses are not decided; on answer likelihood two of three right-to-left seeds learn faster (7.6 nats against 16.1 left-to-right), the third does not |
| before month 3, envelopes per grid cell | `scale-envelope-per-cell` | the four scaling entries cost 33 h on this machine, not 82 h as listed; the longest single run is 2.1 h; 16 of 28 grid rows need more bytes than the 100 MB corpus |
| the unexplained outlier | `core-load-sensitivity`, then `core-load-order-replication` | a first test of 6 pairs showed loaded runs 0.012 nats lower; 12 pairs with alternating order give +0.0026 +/- 0.0020: not replicated. CPU load slows a run by 15 % and does not move its loss. The outlier is inside the spread of equal-seed repeats, which is wider than recorded |

What the runs change in the plan:

- **Warmup.** Every experiment at 1,000 steps keeps at least 100 warmup steps. A run without warmup is
  not a weak baseline, it is a different regime.
- **Load.** Wall-clock bounds are sized for a quiet machine. Two scripts ran at half their throughput
  while CPU jobs of other agents were running, and one was stopped by its bound. Size a bound at 2.5 times
  the quiet estimate, and do not read a latency measured while anything else runs. The loss itself does
  not move under CPU load (`core-load-order-replication`).
- **Thresholds.** Several backlog hypotheses are stated to 0.01 bits per byte. At the smoke configuration
  that needs about 33 seeds per arm. Each such entry needs a larger threshold, more tokens or more seeds
  before it is run; decide per experiment, in its README.
- **Baseline.** Every backlog entry sized at 0.85M parameters and 1,000 steps should start from learning
  rate 6e-3 and weight decay 0.3. `opt-adamw-grid-extension` bracketed the learning rate; the loss is flat
  within noise from 6e-3 to 1e-2 and from decay 0.3 to 0.6, so `opt-family-equal-budget` can start from it.
- **Envelopes.** `scripts/backlog-envelopes` restates every wall clock from the ladder: 17 of the 34 tier-0
  entries with training tokens differ by more than 2x. The scaling-law axis is the outlier:
  `scale-isoflop-byte-grid` and `scale-noise-shifts-optimal-ratio` are listed at 49 h together and come
  out at up to 320 h if every token went through the largest model of each grid. Recomputed per grid cell
  in `scale-envelope-per-cell`: 24 h for those two, 33 h for the four scaling entries.
- **Corpus.** The first pass ran on 1 MB of text. A 100 MB extract of FineWeb is now pinned by repository
  commit, file and checksum, and read through `datasets`. It is not enough for month 3: 16 of the 28
  scaling-grid rows need more bytes, the largest 1.95e9, and a 2 GB corpus held as 64-bit ids is 16 GB of
  memory. Month 3 needs more pinned shards and a narrower id type first.
- **Tokenizer trainer.** The core BPE trainer rescans the corpus at every merge; the incremental trainer of
  `tok-bpe-from-scratch` gives the same merges 16 times faster. Move it into the core before
  `tok-vocab-sweep-bpb`.
- **Pairing.** A pair of runs at equal seed is not a paired comparison: repeats of one seed differ by up
  to 0.026 nats (9 quiet repeats per seed in the two load tests; 0.012 was the range of 7). Compare 3-seed means, and when the other arm is read from an earlier experiment, say so.
- **Still open from weeks 1 to 4:** `tok-bench-domains` and the comparison of the BPE trainer with an
  external one; both need a tokenizer library with a trainer, which is a dependency decision.
- **Still open from month 2:** `tok-vocab-sweep-bpb`, `opt-matrix-budget-crossing`, `data-mixture-doremi`.
- **To repeat:** the decode latency of `arch-kv-sharing-cache` on a quiet machine; Lion with a grid that
  brackets its optimum.

Experiment ids refer to the `backlog.toml` of each axis. All of weeks 1 to 4 is tier 0.

## Week 1 — calibrate the instrument

- **Objective.** Replace guessed envelopes by measured ones, and know how much noise a run carries.
- **Mathematics.** Forward and backward pass of a pre-LN decoder block; cross-entropy in nats and bits per
  byte; why training cost is about 6 FLOPs per parameter per token [@kaplan2020scaling].
- **Read.** [@vaswani2017attention], [@xiong2020layer].
- **Study.** [@nanogpt] next to `src/llmlab/models/gpt.py`: list every difference and why it exists.
- **Build.** A sampling method for the GPT (temperature, top-k) with a test that greedy sampling equals
  argmax of the logits; every post-training experiment needs it.
- **Run.** `core-throughput-ladder`, then `core-seed-determinism`.
- **Expect.** A table of tokens per second and peak memory by model size. For determinism, the three
  executions of `core-byte-gpt-smoke` already spread by 0.003 nats on MPS, so the backlog's 0.001 threshold is
  likely to fail; the useful output is the measured spread, which sets the smallest difference later
  experiments may claim.
- **Deliverable.** Two experiment directories; the wall-clock estimates of the other backlogs restated from
  the ladder.

## Week 2 — tokenizer from scratch, and an honest baseline

- **Objective.** Own a subword tokenizer end to end, and stop comparing against an untuned optimizer.
- **Mathematics.** BPE as greedy pair merging and its link to compression [@sennrich2016neural]; unigram
  language-model tokenization [@kudo2018subword]; the Adam update, bias correction, and why weight decay is
  decoupled [@kingma2014adam] [@loshchilov2017decoupled].
- **Read.** The four papers above, then [@schmidt2024tokenization] for the limit of the compression view.
- **Study.** [@minbpe], [@sentencepiece].
- **Build.** `src/llmlab/tokenizers/bpe.py` with a parity test against the reference merges.
- **Run.** `tok-bpe-from-scratch`, `tok-bench-domains`, `opt-adamw-weak-baseline`.
- **Expect.** Identical merges to the reference; token counts per domain; a tuned learning rate and weight
  decay that later experiments use as their baseline.
- **Deliverable.** A trained tokenizer, a benchmark table, a baseline config.

## Week 3 — data deduplication, and how to fit a scaling law

- **Objective.** Build the two tools that need no large training run: near-duplicate detection, and the
  fitting procedure for scaling laws, checked on published numbers before any of ours exist.
- **Mathematics.** Jaccard similarity, the MinHash estimator and its variance, the banding S-curve
  [@broder1997resemblance]; power-law fits in log space and why the fitting procedure changes the answer
  [@hoffmann2022training] [@besiroglu2024chinchilla].
- **Read.** [@lee2021deduplicating], [@penedo2024fineweb], [@porian2024resolving].
- **Study.** [@datasketch], [@kyo-takano-chinchilla].
- **Run.** `data-minhash-lsh-parity`, `scale-fit-procedure-replication`, `data-dedup-fixed-budget`.
- **Expect.** Detection rates on the analytic curve; a fit that recovers published coefficients, or a
  documented reason why not; a first measured effect of duplicates at a fixed token budget.
- **Deliverable.** A deduplication module with its parity test; a fitting module tested on published data.

## Week 4 — first architectural variations at equal budget

- **Objective.** Change one component at a time against the tuned baseline, with the noise floor from week 1.
- **Mathematics.** Rotary embeddings as rotations in the complex plane [@su2021roformer]; linear attention
  biases [@press2021train]; key-value sharing and what it removes from the cache [@ainslie2023gqa].
- **Read.** The three papers above, and [@wen2025fantastic] before the optimizer comparison.
- **Study.** [@x-transformers].
- **Build.** RoPE, ALiBi and grouped-query attention, each with a parity test.
- **Run.** `arch-position-extrapolation`, `arch-kv-sharing-cache`, `opt-family-equal-budget`.
- **Expect.** Whether the differences exceed the measured noise. A null result at this scale is a result.
- **Deliverable.** Three experiment directories and a one-page month review that reorders what follows.

## Months 2 to 6

| month | milestone | experiments it draws on |
|---|---|---|
| 2 | tokenizer and model co-design; optimizer schedules; data filtering and mixtures | `tok-vocab-sweep-bpb`, `tok-digit-arithmetic`, `opt-warmup-beta2-schedule`, `opt-matrix-budget-crossing`, `data-quality-filter-ablation`, `data-mixture-doremi` |
| 3 | an empirical scaling study on this machine, with a held-out extrapolation test | `scale-isoflop-byte-grid`, `scale-heldout-compute-extrapolation`, `scale-noise-shifts-optimal-ratio` |
| 4 | post-training on verifiable tasks | `rl-grpo-vs-rft-verifiable`, `rl-dpo-ipo-kto-vs-grpo`, `rl-proxy-reward-overoptimisation` |
| 5 | systems: memory-bound versus compute-bound on Apple silicon; sparse and recurrent architectures | `kern-roofline-apple-gemm`, `kern-tiled-attention-memory`, `kern-paged-kv-allocator`, `arch-moe-active-params`, `arch-fixed-state-copy` |
| 6 | one original question chosen from what months 1 to 5 showed, and a written report | to be chosen |

## Decisions that are the owner's

- **Paid compute.** Four backlog experiments are tier 1: `kern-triton-matmul-autotune`,
  `kern-triton-attention-vs-flash`, `opt-muon-124m-replication`, `arch-hybrid-ssm-attention`. Their cost
  figures rest on hourly rates the surveys assumed; get a quote before deciding. Without a rented NVIDIA GPU,
  the kernel axis stops at what Metal and MLX can show: CUDA and Triton do not run here.
- **New dependencies.** Several experiments need `mlx`, `transformers`, `tokenizers` or `datasets`. Each is
  added in the unit of work that first needs it.
- **Order.** The table above is one defensible order. Month 3 is the most expensive in machine time and can
  swap with month 4.

## What is not in this roadmap

- Distributed training. It needs several GPUs and belongs after a tier-1 decision.
- A ranked list of original research directions. The surveys record open questions and controversies per
  axis; choosing among them is the month-6 decision, to be made from results.
