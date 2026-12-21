# arch-kv-sharing-cache

Backlog entry `arch-kv-sharing-cache` (`research/axes/03-architectures/`): how much of the key-value cache
can be removed before the loss moves. Four arms, all with 8 query heads of width 16 on the lab's 4-layer,
128-wide byte model, trained in one script on the same data, seeds, optimizer setting and budget.

| arm | attention | parameters | cached elements per token per layer |
|---|---|---|---|
| `mha8` | the core `GPT`, 8 key heads and 8 value heads | 854,272 | 2 x 8 x 16 = 256 |
| `gqa2` | grouped-query, 2 key-value heads [@ainslie2023gqa] | 755,968 | 2 x 2 x 16 = 64 |
| `mqa` | multi-query, 1 key-value head [@ainslie2023gqa] | 739,584 | 2 x 16 = 32 |
| `mla` | latent, d_c = 4 d_h = 64, rotary key d_R = d_h / 2 = 8 [@deepseekai2024deepseekv2] | 842,496 | 64 + 8 = 72 |

**The multi-head arm is not the recorded baseline.** Every recorded run of this lab has 4 heads of width
32. `mha8` has the same 854,272 parameters and a different function, so no recorded loss is a reference
here: the reference is trained in this run.

**Where the definitions come from.** Each was read from its source on 2026-12-20 and is quoted, with
section and equation numbers, in the docstring of `kv_sharing.py`: grouped and multi-query attention from
section 2.2 of [@ainslie2023gqa]; latent attention from equations 9 to 19, table 1 and section 3.1.2 of
[@deepseekai2024deepseekv2], with the placement of its two RMS norms read from the public reference code
(repository and commit in the docstring); the rotation from section 3.2.2 of [@su2021roformer].

**What the sources do not fix, and what was chosen.**

- Group membership: contiguous, query head h reads key-value head h // 4 (`gqa2`) or 0 (`mqa`).
- Initial weights: every arm starts from an initialised core model. A grouped arm keeps all query rows, the
  output projection, and for each group the key and value rows of its first head. The paper's mean-pooling
  converts trained checkpoints; on fresh weights it would shrink their scale, by 2 for `gqa2`. Nothing here
  is uptrained.
- Query latent of `mla`: d_c' = 4 d_h = 64. The paper's model has 128 heads of width 128 on a 5,120-wide
  state, d_c = 512, d_c' = 1,536, d_R = 64 (its section 3.1.2). Its d_c' is 12 d_h, which here would be 192,
  wider than the 128-wide state it is supposed to compress.
- `mla` keeps the learned position table like every other arm, and adds the rotary key of its definition.
  It is the only arm with a relative-position signal.
- Left out of `mla`: the "additional scaling factors at the width bottlenecks" of section 3.1.2, for which
  the paper gives no value.

**Resolution.** `core-noise-floor` gives 0.023 nats (0.033 bits per byte) as the smallest difference of two
3-seed means that means something, and says that a 0.01 bits per byte threshold needs about 33 seeds per
arm. The backlog's thresholds are 0.01 bits per byte, 0.0069 nats. Three seeds do not resolve them, so the
hypotheses below are restated at 0.023 nats and the backlog's own statements get the verdicts this design
allows:

| backlog statement | what this run can say |
|---|---|
| `gqa2` within 0.01 bits/byte of `mha8` | never confirmed; refuted if the gap exceeds 0.0069 + 0.023 = 0.030 nats; otherwise undecided |
| `mqa` worse than `gqa2` by more than 0.01 bits/byte | confirmed above +0.030 nats; refuted below 0.0069 - 0.023 = -0.016; otherwise undecided |
| `mla` no worse than `gqa2` | refuted above +0.023 nats; otherwise not refuted, and not attributable to the compression (H4) |

The 0.023 was measured on the 4-head model at another learning rate. Rule fixed before the run:
`report.py` uses the larger of 0.023 and two standard errors computed from this run's own seed spread,
pooled over the four arms.

## Hypothesis

Written before the run, on 2026-12-20. Differences are of 3-seed means of the final validation loss.

- **H1 (grouped is not resolvably different from multi-head).** |`gqa2` - `mha8`| < 0.023 nats (0.033 bits
  per byte). Prediction: +0.015, between 0.000 and +0.035; about even odds of holding. Holding means no
  difference was detected, which bounds the true gap near 0.046 nats, not at the backlog's 0.007.
- **H2 (one key-value head is resolvably worse than eight).** `mqa` - `mha8` > 0.023 nats. Prediction:
  +0.035, between +0.015 and +0.060.
- **H3 (the backlog's ordering, at a threshold the design resolves).** `mqa` - `gqa2` > 0.023 nats.
  Prediction: +0.020, between 0.000 and +0.040. I expect this one to fail, which leaves the ordering of
  `mqa` and `gqa2` undecided rather than refuted.
- **H4 (latent is no worse than grouped at a similar cache).** `mla` - `gqa2` < +0.023 nats. Prediction:
  -0.020, between -0.050 and +0.010. The comparison is tilted towards `mla`: it has 86,528 more parameters
  and a rotary key, and full rotary positions were worth 0.049 nats in `arch-rope-vs-learned`. Holding does
  not show that the compression is free; failing would be the informative outcome.
- **H5 (cache accounting, exact).** The stores of a cached decode hold 256, 64, 32 and 72 elements per token
  and per layer, counted on the tensors and asserted equal to the closed form in every run.
- **H6 (decode latency, not a blind prediction).** On CPU, `gqa2` and `mqa` decode within 25 % of `mha8`,
  and `mla` is more than 25 % slower. Latency does not depend on the values of the weights, so it was
  observed while writing the code: 1.04 ms per byte for `mha8`, x1.06 for `gqa2`, x0.89 for `mqa`, x1.67 for
  `mla`, with timed passes of one arm up to 40 % apart. The run repeats that measurement on trained weights
  and keeps the fastest pass of each arm.

## Envelope

| quantity | bound |
|---|---|
| runs | 4 arms x 3 seeds (1, 2, 3) = 12; 1,000 steps x 64 x 256 = 16,384,000 bytes each, 196,608,000 in total |
| order | seed by seed, the four arms inside each seed, so that a change of machine load hits every arm |
| parameters | 854,272 / 755,968 / 739,584 / 842,496, asserted equal to a closed form |
| evaluation | 1,024 windows of 256 bytes, as in the recorded runs |
| before training | 10 self-checks on CPU, then one forward and backward pass of each arm on the training device |
| decode, per run | on CPU: the first 256 validation bytes, one at a time, batch 1; one pass compared with the full forward pass (bound 0.001 logits), then 2 timed passes; about 1 s |
| memory | 2.0 GB in the backlog; one attention matrix is 64 x 8 x 256 x 256 floats, 134 MB, twice the 4-head model's |
| wall clock | 180 s per run and 1,100 s for the script (12 x 70 s x 1.3), both enforced |
| tier | 0, cost 0 USD |

The wall-clock bound is the weak point of this envelope. The 37 s per run it rests on was measured with 4
heads. With 8 heads a full-size training step took 1.13 s against 0.88 s on CPU (+28 %, one measurement on
a shared machine); if the GPU pays the same, the run takes about 12 x 47 + 15 = 580 s of the 1,100. The
bound allows 70 s per run because other jobs share the machine while this runs. No GPU
measurement exists: this experiment was written and validated on CPU only. Past 1,100 s the script is killed
and nothing is written.

## Result

Run on 2026-12-20: 12 runs in 1,066 s, under the 1,100 s bound by 3 %. CPU pilots of other experiments were
running at the same time: steady training throughput was about 224,000 bytes/s against about 480,000 on a
quiet machine. `core-load-order-replication` found no shift of the loss under CPU load (+0.0026 +/- 0.0020 nats); every
timing below depends on it.

| arm | loss per seed (nats) | mean | seed stdev | parameters | cache elements per token and layer |
|---|---|---|---|---|---|
| `mha8` | 1.5601, 1.5592, 1.5612 | 1.5602 | 0.0010 | 854,272 | 256 |
| `gqa2` | 1.5725, 1.5785, 1.5955 | 1.5822 | 0.0119 | 755,968 | 64 |
| `mqa` | 1.5649, 1.5746, 1.6018 | 1.5804 | 0.0191 | 739,584 | 32 |
| `mla` | 1.4896, 1.4873, 1.4886 | 1.4885 | 0.0012 | 842,496 | 72 |

- **H1 held, barely.** `gqa2` - `mha8` = +0.0220 nats against a threshold of 0.0230; predicted +0.015. No
  difference was detected, and a gap this close to the threshold is not evidence that there is none.
- **H2 failed.** `mqa` - `mha8` = +0.0202 nats, below the 0.023 threshold; predicted +0.035. One key-value
  head was not resolvably worse than eight.
- **H3 failed, as expected.** `mqa` - `gqa2` = -0.0018 nats. The ordering of the two shared arms is
  undecided.
- **H4 held.** `mla` - `gqa2` = -0.0937 nats; predicted -0.020, outside the predicted interval. `mla` is
  also 0.0717 nats better than `mha8` (no hypothesis). The comparison was tilted before the run: `mla`
  carries a rotary key, and full rotary positions alone were worth 0.049 nats in `arch-rope-vs-learned`.
  The run cannot say how much of the gain is the rotary key and how much the latent projection.
- **H5 held.** 256, 64, 32 and 72 cached elements per token and layer, counted on the tensors.
- **H6 failed, and the measurement is not usable.** Against `mha8`: `gqa2` x0.82, `mqa` x0.63, `mla` x1.04;
  the hypothesis put `gqa2` and `mqa` within 25 % and `mla` more than 25 % slower. The slowest timed pass of
  an arm was 3.52 times its fastest under the CPU load above, so the 25 % band means nothing here. The
  latency comparison has to be repeated on a quiet machine before it is read.

Unpredicted: the shared arms spread ten times more across seeds than `mha8` and `mla` (0.012 and 0.019 nats
against 0.001). In both, seed 3 is the outlier (1.5955, 1.6018). With three seeds this is one observation
per arm, not a measured variance; it is why H1 to H3 sit so close to the threshold.

Backlog statements at 0.01 bits per byte: undecided for both shared arms, not refuted for `mla`.

## Does not show

- Anything beyond 0.85M parameters, 16M bytes per run, a 1 MB corpus, 4 layers and a 256-byte context. The
  whole multi-head cache is 256 x 256 x 4 = 262,144 floats, about 1 MB: nothing here speaks for 128 heads,
  60 layers or a 128K context, where the cache is the binding constraint.
- The backlog's 0.01 bits per byte statements; see the table above.
- A comparison at equal parameters. `gqa2` has 11.5 % fewer parameters than `mha8`, `mqa` 13.4 % fewer,
  `mla` 1.4 % fewer. A loss of the shared arms can come from the missing parameters as much as from the
  sharing; the ablation of [@deepseekai2024deepseekv2] (its appendix D) realigned parameters by changing the
  number of layers, this run does not.
- What the latent compression costs on its own. `mla` differs from `gqa2` by the compression, the rotary
  key and 86,528 parameters at once. Equations 9 to 13 without the rotary part would cache 64 elements,
  exactly `gqa2`'s, and would separate them; that arm is not in this run.
- Latent attention as deployed. Here the latent is half of the 128-wide key, in the paper 512 of 16,384;
  the query latent is a lab choice; the scaling factors are absent.
- Grouped-query attention as published: [@ainslie2023gqa] uptrains encoder-decoder checkpoints, this run
  trains a decoder from scratch.
- A decode speed-up or its absence on an accelerator. Latency is measured on CPU, batch 1, teacher-forced,
  without sampling; decoding has a new tensor shape at every position and its cost on MPS was not measured.
  `mla` re-expands keys and values from the stored latents at every step; the paper's inference form, which
  absorbs W_UK into W_UQ and W_UV into W_O, is not implemented. The 25 % band of H6 has no measured noise
  floor behind it.
- Training throughput says nothing about decoding: training recomputes every key and value, so sharing
  saves almost nothing there.
- A paired comparison at equal seed: repeats of one seed differ by up to 0.012 nats
  (`core-repeat-spread-tuned`).

## Verification

```
$ uv run llmlab run experiments/arch-kv-sharing-cache
$ uv run python experiments/arch-kv-sharing-cache/report.py
```

`report.py` prints, per arm, the seeds, the 3-seed mean and standard deviation in nats and in bits per byte,
the parameters, the cached elements, the steady training bytes per second and the decode latency, then one
line per hypothesis and per backlog statement with the measured number against its threshold.

The run starts with the checks of `kv_sharing.verify` and writes their names under `self_checks`: grouped
attention with one group per head equals the core attention; query head h reads key-value head
h // group size, against an explicit loop over heads; latent attention equals equations 9 to 19 written head
by head; the rotation equals a complex multiplication and its scores depend only on the distance; no arm
lets a future token change a past logit; weights outside the change start equal to the core model's;
parameter counts equal the closed form; cached decoding returns the logits of the full forward pass and
stores the closed-form number of elements. The comparisons run on attention weights redrawn at standard
deviation 0.1: at the lab's initial 0.02 the attention is nearly uniform and a wrong key or position would
pass. Before the run, 11 deliberately broken copies of the module
(wrong group, unrotated key, ignored position, missing norm, swapped concatenation and others) were each
rejected by these checks, at widths 128 and 32.

Validated on CPU only: the whole script on a 32-wide model for 30 steps, and on the registered model for
24 steps. The GPU path is first exercised by the run itself, starting with the pass on the training device.
