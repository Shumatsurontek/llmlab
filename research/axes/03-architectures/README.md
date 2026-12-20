# Axis 03 — Model architectures

Scope: what replaces or improves each part of the decoder-only Transformer (normalisation, positions,
attention, feed-forward, the sequence mixer itself), judged on quality per unit of compute, long context,
and the memory/latency trade-off at decode time.

Status of every reference: **unverified** until `scripts/verify-refs` resolves it. Twelve papers cannot
cover the twenty architectures of the brief; what was dropped is listed at the end of "Recent advances".
Arithmetic marked *lab arithmetic* is derived here from cited formulas and is not a published result.

## Foundations

**Attention.** With queries, keys and values $Q, K, V$ and head width $d_k$ [@vaswani2017attention]:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,\qquad
\mathrm{MultiHead}=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W^O .$$

A self-attention layer costs $O(n^2 d)$ with $O(1)$ sequential operations and path length $O(1)$; a
recurrent layer costs $O(n d^2)$ with $O(n)$ sequential operations and path length $O(n)$; attention
restricted to a neighbourhood of size $r$ costs $O(r\,n\,d)$ with path length $O(n/r)$
[@vaswani2017attention]. Every alternative below moves along that trade-off. A decoder-only model is the
same block with a causal mask, which is what the lab baseline implements.

*Lab arithmetic, where the quadratic term starts to matter.* A block holds $12d^2$ weights (the count used
by [@gu2023mamba] to size its blocks), so about $24d^2$ FLOPs per token; the score matrix and the weighted
sum add about $4nd$ FLOPs per token. The two are equal at $n = 6d$: 768 tokens at $d=128$, about 25K
tokens at $d=4096$. Below that length the feed-forward and projections dominate, not attention.

**Normalisation placement.** Post-LN, the original form, is $x_{l+1}=\mathrm{LN}(x_l+F(x_l))$
[@vaswani2017attention]; Pre-LN is $x_{l+1}=x_l+F(\mathrm{LN}(x_l))$ with one final LayerNorm. At
initialisation the gradient of the last feed-forward matrix satisfies [@xiong2020layer]

$$\left\|\frac{\partial\tilde{\mathcal L}}{\partial W^{2,L}}\right\|_F\le O\!\big(d\sqrt{\ln d}\big)\ \text{(Post-LN)},
\qquad \le O\!\Big(d\sqrt{\tfrac{\ln d}{L}}\Big)\ \text{(Pre-LN)},$$

so the Post-LN bound does not shrink with depth $L$, which is the paper's explanation of why Post-LN needs
learning-rate warm-up and Pre-LN does not [@xiong2020layer].

**Positions.** Sinusoidal encodings are added to the input; learned embeddings gave nearly identical
results in the original paper [@vaswani2017attention]. RoPE instead rotates each pair of coordinates of
queries and keys by an angle proportional to the position, $f(x_m,m)=R^d_{\Theta,m}Wx_m$ with
$\theta_i=10000^{-2(i-1)/d}$, so that [@su2021roformer]

$$q_m^\top k_n = x_m^\top W_q^\top R^d_{\Theta,\,n-m} W_k\, x_n ,$$

a function of the offset $n-m$ only. ALiBi adds no embedding and biases the scores of query $i$
[@press2021train]:

$$\mathrm{softmax}\big(q_iK^\top + m\cdot[-(i-1),\dots,-2,-1,0]\big),$$

with a fixed, unlearned slope $m$ per head taken from a geometric sequence ($2^{-1},\dots,2^{-8}$ for 8
heads) [@press2021train].

**Key-value cache.** Decoding caches keys and values of all past tokens. Per token, with $n_h$ heads of
width $d_h$ and $l$ layers, the cache holds [@deepseekai2024deepseekv2]:

| Mechanism | Elements per token |
|---|---|
| Multi-head (MHA) | $2\,n_h d_h\, l$ |
| Grouped-query (GQA), $n_g$ groups | $2\,n_g d_h\, l$ |
| Multi-query (MQA) | $2\,d_h\, l$ |
| Latent (MLA) | $(d_c+d_h^R)\, l$ |

GQA shares one key head and one value head among a group of query heads; one group is MQA and one group
per head is MHA [@ainslie2023gqa]. MLA caches a single latent per token and re-expands it
[@deepseekai2024deepseekv2]:

$$c_t^{KV}=W^{DKV}h_t,\quad k_t^{C}=W^{UK}c_t^{KV},\quad v_t^{C}=W^{UV}c_t^{KV},\quad
k_t^{R}=\mathrm{RoPE}(W^{KR}h_t),$$

where the small rotary key $k_t^R$ is shared by all heads and concatenated to each content key, so only
$c_t^{KV}$ and $k_t^R$ are stored [@deepseekai2024deepseekv2].

**Mixture of experts.** A router scores $N$ expert feed-forward networks, $p(x)=\mathrm{softmax}(W_r x)$,
and the layer outputs $y=\sum_{i\in\mathcal T}p_i(x)E_i(x)$ over the top-$k$ set $\mathcal T$; Switch uses
$k=1$ [@fedus2021switch]. Parameters grow with $N$ while each token pays for $k$ experts. Balance is
enforced by an auxiliary loss and a hard capacity [@fedus2021switch]:

$$\mathrm{loss}=\alpha\,N\sum_{i=1}^{N}f_iP_i,\qquad
\text{capacity}=\frac{\text{tokens per batch}}{N}\times\text{capacity factor},$$

with $f_i$ the fraction of tokens routed to expert $i$ and $P_i$ its mean router probability; tokens
beyond capacity skip the expert through the residual path [@fedus2021switch]. DeepSeekMoE splits experts
finer and always applies $N_s$ shared ones [@deepseekai2024deepseekv2]:

$$h'_t=u_t+\sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(u_t)+\sum_{i=1}^{N_r}g_{i,t}\,\mathrm{FFN}^{(r)}_i(u_t),$$

where $g_{i,t}$ keeps the top-$K_r$ router scores and zeroes the rest [@deepseekai2024deepseekv2].

**Recurrences on a fixed-size state.** Replacing the softmax by a kernel $\phi(q)^\top\phi(k)$ lets the
sum over the past be factored out, giving for causal attention [@katharopoulos2020transformers]

$$V'_i=\frac{\phi(Q_i)^\top s_i}{\phi(Q_i)^\top z_i},\qquad
s_i=s_{i-1}+\phi(x_iW_K)(x_iW_V)^\top,\quad z_i=z_{i-1}+\phi(x_iW_K),$$

with $\phi(x)=\mathrm{elu}(x)+1$: $O(n)$ instead of $O(n^2)$, and a constant-size state at decode time
[@katharopoulos2020transformers]. Retention adds an exponential decay and keeps an exactly equivalent
parallel form [@sun2023retentive]:

$$\mathrm{Retention}(X)=(QK^\top\odot D)V,\quad D_{nm}=\gamma^{\,n-m}\ (n\ge m),\ 0\ \text{otherwise}
\qquad\Longleftrightarrow\qquad S_n=\gamma S_{n-1}+K_n^\top V_n,\ \ o_n=Q_nS_n .$$

A state-space layer discretises $h'(t)=Ah(t)+Bx(t),\ y(t)=Ch(t)$ into [@gu2023mamba]

$$h_t=\bar A h_{t-1}+\bar B x_t,\quad y_t=Ch_t,\qquad
\bar A=\exp(\Delta A),\quad \bar B=(\Delta A)^{-1}(\exp(\Delta A)-I)\,\Delta B ,$$

and Mamba makes $B$, $C$ and the step $\Delta$ functions of the current input, so the layer chooses per
token what to keep or forget [@gu2023mamba]. Mamba-3 replaces the update by
$h_t=\alpha_th_{t-1}+\beta_tB_{t-1}x_{t-1}+\gamma_tB_tx_t$ with $\alpha_t=e^{\Delta_tA_t}$,
$\beta_t=(1-\lambda_t)\Delta_te^{\Delta_tA_t}$, $\gamma_t=\lambda_t\Delta_t$, where $\lambda_t=1$ recovers
the Mamba-2 rule [@lahoti2026mamba].

The three share one shape, $S_t=a_t\,S_{t-1}+\mathrm{write}(x_t)$ with a linear read-out: $a_t=1$ for
linear attention, a fixed $\gamma$ for retention, an input-dependent $\exp(\Delta_tA)$ for a selective
SSM. Reading them as one family is this lab's summary of the three formulas above, not a result taken
from a cited paper.

## Founding papers

- [@vaswani2017attention] — the Transformer: attention, multi-head, Post-LN, sinusoidal positions, and
  the complexity table. Encoder-decoder in the original; this lab studies the decoder-only half.
- [@xiong2020layer] — why Pre-LN trains without warm-up: a gradient bound at initialisation.
- [@su2021roformer] — RoPE. Its experiments are translation, BERT-style pre-training, a Performer on
  enwik8 and Chinese long-text matching; no large autoregressive language model is tested.
- [@press2021train] — ALiBi and the first systematic measurement of length extrapolation.
- [@katharopoulos2020transformers] — linear attention as a recurrence; origin of the "attention is an
  RNN with a matrix state" view.
- [@fedus2021switch] — top-1 routed mixture of experts, load balancing, capacity factor.

## Recent advances

**Cheaper caches (2023–2024).** On T5-XXL, moving decoder attention from multi-head to multi-query cut
the reported time per sample from 1.51 to 0.24 while the average score fell from 47.2 to 46.6; 8 groups
kept 47.1 at 0.28 [@ainslie2023gqa]. DeepSeek-V2 sets $d_c=4d_h$ and $d_h^R=d_h/2$, which the paper
equates to the cache of GQA with 2.25 groups while claiming quality above MHA
[@deepseekai2024deepseekv2]. *Lab arithmetic* from its configuration ($n_h=128$, $d_h=128$, $l=60$,
$d_c=512$, $d_h^R=64$): MHA would cache $2\cdot128\cdot128\cdot60=1{,}966{,}080$ elements per token, MLA
$(512+64)\cdot60=34{,}560$, a factor of 57; at 128,000 tokens and 2 bytes per element that is 503 GB
against 8.8 GB.

**Mixture of experts as the default feed-forward (2024).** DeepSeek-V2 uses 2 shared and 160 routed
experts per layer with 6 routed experts active, for 236B total and 21B active parameters (8.9%), and
reports 42.5% lower training cost than DeepSeek 67B [@deepseekai2024deepseekv2]. Its
balancing uses three losses (expert, device, communication) with $\alpha_1=0.003$ for the expert-level
term [@deepseekai2024deepseekv2], against the single $\alpha=10^{-2}$ loss of Switch [@fedus2021switch].

**Selective state spaces (2023–2026).** Mamba trains in time linear in length and decodes without a cache
of past elements; it reports 99.8% on selective copying and induction-head generalisation from length
256 to $2^{20}$ [@gu2023mamba]. Mamba-3 adds the trapezoidal update above, complex-valued transitions
equivalent to a data-dependent rotary embedding, and a multi-input multi-output (MIMO) update
[@lahoti2026mamba]. On 100B FineWeb-Edu tokens it reports perplexities of 10.51 (Transformer), 10.45
(Gated DeltaNet), 10.47 (Mamba-2), 10.35 (Mamba-3) and 10.24 (Mamba-3 MIMO) at 1.5B parameters
[@lahoti2026mamba].

**Hybrids (2024–2026).** At 8B parameters and up to 3.5T tokens, a model with 43% Mamba-2, 7% attention
and 50% MLP layers beat the Transformer on all 12 standard tasks (+2.65 points on average) and is
predicted to generate up to 8 times faster [@waleffe2024empirical]. The Mamba-3 authors train their own
hybrids at a 5:1 ratio of linear layers to attention and predict that linear layers will mostly be used
inside hybrids [@lahoti2026mamba]. The maintainers of the main linear-attention library report that its
gated delta-rule layer was integrated into Qwen3-Next [@flash-linear-attention].

**Retention (2023).** RetNet reports decoding 8.4 times faster with 70% less memory than a Transformer
with a KV cache for a 7B model at 8K tokens, and better perplexity than the Transformer above 2B
parameters [@sun2023retentive]. See the limits section before relying on it.

**Left out under the 12-paper bound** (ids resolved on arXiv, deliberately not cited as sources here):
DeepSeekMoE original paper (2401.06066; covered through DeepSeek-V2), Mamba-2 and structured state space
duality (2405.21060), Gated Delta Networks (2412.06464), "Repeat After Me" on copying limits of fixed-state
models (2402.01032), Longformer for sliding-window and sparse attention (2004.05150), Jamba (2403.19887),
the DeepSeek-V3 report (2412.19437). Not searched at all: RWKV, xLSTM, BigBird-style sparse attention,
encoder-decoder models after 2017, differential and other post-2024 attention variants. FlashAttention is
an exact kernel, not an architecture; it belongs to axis 07 [@dao2022flashattention].

## Competing approaches

| Approach | Training cost in length $n$ | Decode state | Exact recall of any past token | Main evidence |
|---|---|---|---|---|
| Full attention | $O(n^2d)$ | grows with $n$: $2n_hd_h$ per token and layer | yes | [@vaswani2017attention] |
| GQA / MQA / MLA | $O(n^2d)$ | grows with $n$, smaller constant | yes | [@ainslie2023gqa] [@deepseekai2024deepseekv2] |
| Windowed attention, width $r$ | $O(r\,n\,d)$ | $O(r)$ | only within $r$ | [@vaswani2017attention] |
| Linear attention | $O(n)$ | constant | no | [@katharopoulos2020transformers] |
| Retention | $O(n)$ chunkwise | constant | no | [@sun2023retentive] |
| Selective SSM | $O(n)$ | constant | no | [@gu2023mamba] [@lahoti2026mamba] |
| Hybrid, few attention layers | $O(n^2d)$ on those layers only | grows with $n$ on those layers only | yes | [@waleffe2024empirical] |

The "no" entries restate that a fixed-size state must compress the context [@lahoti2026mamba]; no
impossibility proof is cited here (see the papers left out above).

Answers to the brief's questions, as far as the sources go:

- *Fundamental limit of the Transformer.* Cost quadratic in length for training and a decode state that
  grows linearly with the context [@vaswani2017attention] [@deepseekai2024deepseekv2]. Positions are a
  second limit: sinusoidal and rotary models degrade shortly past the training length [@press2021train].
- *Reducing the quadratic term.* Either restrict what is attended [@vaswani2017attention], or replace the
  softmax by a form that factorises into a recurrence [@katharopoulos2020transformers]
  [@sun2023retentive] [@gu2023mamba]. Shrinking the cache (GQA, MLA) does not change the exponent, only
  the constant [@deepseekai2024deepseekv2].
- *Why MoE adds parameters without adding compute.* The router selects $k$ of $N$ expert networks per
  token, so stored parameters scale with $N$ and FLOPs with $k$ [@fedus2021switch]; what does scale with
  $N$ is memory and, across devices, communication, which is why DeepSeek-V2 needs device-level and
  communication balancing terms [@deepseekai2024deepseekv2].
- *Recurrent models, for and against.* For: constant decode state and time per token [@gu2023mamba]
  [@sun2023retentive]. Against: the context must be compressed into that state, and the Transformer
  baseline keeps substantially stronger retrieval scores [@lahoti2026mamba]; at 8B parameters pure SSMs
  lag on five-shot MMLU, phonebook lookup and long-context reasoning [@waleffe2024empirical].
- *Memory, latency, throughput, quality.* MQA buys the most speed and loses the most quality, GQA sits
  between [@ainslie2023gqa]; MoE trades memory for quality at fixed FLOPs [@fedus2021switch]; fixed-state
  mixers trade recall for constant decode cost [@lahoti2026mamba]; hybrids pay attention cost on a
  minority of layers to recover recall [@waleffe2024empirical].

## Known limits and controversies

- **"Matches Transformers" versus copying.** Mamba claimed parity with Transformers twice its size
  [@gu2023mamba]; the controlled 8B study found pure SSMs behind on copying and in-context learning
  [@waleffe2024empirical]; the Mamba-3 authors now state the retrieval weakness of a fixed state as given
  [@lahoti2026mamba]. The field has converged on hybrids, not on replacement.
- **Margins are small and self-reported.** At 1.5B parameters the five models of the Mamba-3 comparison
  span 10.24–10.51 perplexity, and at 180M Gated DeltaNet (16.52) is ahead of Mamba-3 SISO (16.59)
  [@lahoti2026mamba]. All baselines are trained by the authors of the proposed model. The same paper's
  text says Mamba-2 is no better than random on state tracking while its table gives Mamba-2 47.81 on
  arithmetic without brackets (0.90 on parity) [@lahoti2026mamba]; read the tables, not the summary.
- **RetNet as "successor".** In RetNet's own cost table, a Transformer with FlashAttention at 6.7B and
  8,192 tokens uses 51.4 GB and 16,230 words/s against 48.0 GB and 17,459 words/s for RetNet
  [@sun2023retentive]: most of the training advantage disappears against an optimised attention kernel
  [@dao2022flashattention]. Whether its decode-time advantage survived GQA-style caches is an open
  question for this lab; no source checked here settles it.
- **Extrapolation claims.** ALiBi's evidence is perplexity on text, where recent context dominates; the
  author of [@x-transformers] notes that its bias may prevent attending beyond about 1K tokens and offers
  a switch to apply it to a subset of heads. Whether ALiBi-style biases help or hurt long-range retrieval
  is an open question here.
- **GQA evidence is narrower than its adoption.** The paper tests encoder-decoder T5 only, with
  conversion from multi-head checkpoints and no from-scratch comparison [@ainslie2023gqa].
- **MLA "stronger than MHA".** The claim and the 93.3% cache reduction come from the model's own report,
  and the 93.3% is measured against a different, earlier model [@deepseekai2024deepseekv2]. Open question:
  does MLA match MHA at equal parameters in an independent small-scale run?
- **MoE costs that parameter counts hide.** Balance has to be bought with an auxiliary loss, tokens
  beyond an expert's capacity are dropped, and the router is cast to higher numeric precision than the
  rest of the model for stability [@fedus2021switch]. Every expert still occupies memory: 236B
  parameters stored for 21B used per token [@deepseekai2024deepseekv2].
- **Pre-LN theory is about initialisation.** The bound assumes single-head attention and Gaussian inputs
  and says nothing about the end of training [@xiong2020layer].
- **Hardware lottery.** The official Mamba code lists Linux as a requirement and CUDA for its fused scan
  [@mamba]; the linear-attention library is built on Triton kernels [@flash-linear-attention]. On this
  lab's MPS machine neither applies, so tier-0 timings of recurrent mixers measure the lab's
  implementation, not the architecture.

## Experiments

Six experiments are specified in `backlog.toml`; envelopes are estimates, derived in "Compute and cost".

| id | Question | Tier |
|---|---|---|
| `arch-position-extrapolation` | Which position scheme survives 4x the training length? | 0 |
| `arch-kv-sharing-cache` | How much cache can GQA, MQA and MLA remove before loss moves? | 0 |
| `arch-moe-active-params` | Does MoE beat dense at equal active parameters, and does routing collapse? | 0 |
| `arch-fixed-state-copy` | Where do linear attention, retention and a selective SSM stop copying? | 0 |
| `arch-context-scaling-bench` | Measured cost and memory versus context for five mixers | 0 |
| `arch-hybrid-ssm-attention` | Does a 5:1 hybrid recover recall at 125M parameters? | 1 |

Order: positions first (every later experiment needs a model that runs past 256 tokens, which learned
positions forbid), then the scaling bench (it produces the reusable mixer library and the measured
throughputs that replace the assumptions below), then the three quality experiments.

Not in the backlog: a Pre-LN versus Post-LN warm-up study. The bound of [@xiong2020layer] separates the
two by a factor $\sqrt L$, about 3.5 at 12 layers; whether that is visible at this scale is unknown, and
the sixth slot went to the only tier-1 experiment. Arms are not parameter-matched unless stated; each run
reports its own parameter count.

Corpus caveat: the baseline run in `experiments/core-byte-gpt-smoke/` trains on tiny-shakespeare capped at
2,000,000 bytes with a 10% validation split, so a 16M-token run is at least about 9 passes over at most
1.8M training bytes. The 4.5M-parameter arms of `arch-moe-active-params` are likely to overfit that
corpus, and the 0.01–0.02 bits/byte thresholds of the tier-0 hypotheses are untested against seed noise.
Both need a larger corpus from axis 01 or a first run that measures the seed spread.

## Reference implementations

- `src/llmlab/models/gpt.py` — the lab baseline: Pre-LN, learned positions, full causal attention. Every
  experiment is a controlled replacement of one of its modules.
- [@x-transformers] — rotary and ALiBi positions, `attn_kv_heads` for grouped key-value heads, a
  `pre_norm` switch. Pure PyTorch, so usable for parity tests of the lab's own modules.
- [@deepseek-v3] — `inference/model.py` contains `MLA`, `Gate`, `Expert` and `MoE` classes; inference
  only, and the weights are under a separate model licence.
- [@mamba] — `mamba_ssm/modules/` holds the Mamba, Mamba-2 and Mamba-3 blocks; a tier-1 dependency.
- [@flash-linear-attention] — retention, gated linear attention, delta-rule and Mamba-2 layers with
  chunkwise kernels; a tier-1 dependency.

## Metrics

- **Quality:** validation loss in bits/byte (nats divided by $\ln 2$), mean and spread over 3 seeds; a
  difference below the seed spread is reported as no difference.
- **Parameters:** total and *active per token*, reported separately for MoE.
- **Compute:** analytic FLOPs per token ($24d^2+4nd$ per attention block, adapted per mixer) next to
  measured training tokens/s.
- **Memory:** peak allocated memory in training; decode state in elements per token (cache) or per
  sequence (recurrent state), counted from tensor shapes, not inferred.
- **Latency:** decode ms/token as a function of context length; the fitted exponent matters more than
  the constant.
- **Extrapolation:** loss at $kL$ divided by loss at the training length $L$.
- **Recall:** per-byte copy accuracy against string length; phonebook-lookup accuracy at tier 1.
- **Routing:** per-layer expert load histogram, share of the most-used expert, fraction of dropped tokens.
- **Scaling behaviour:** slope of loss against log parameters over at least three sizes; one size is an
  anecdote.

## Skills required

- Linear algebra of rotations and low-rank factorisations (RoPE, MLA); complex exponentials.
- Linear ODEs and their discretisation (zero-order hold, trapezoidal rule) for state-space layers.
- Kernel feature maps and associative rewriting of sums (linear attention, chunkwise forms).
- PyTorch at the tensor level: gather/scatter for expert dispatch, cumulative scans, masking, caches.
- Benchmarking on MPS: device synchronisation before timing, warm-up steps, fixed token budgets.
- Experimental statistics: seeds, spreads, and refusing conclusions inside the noise.
- For tier 1: CUDA toolchains, Triton kernels, mixed precision.

## Compute and cost

Two numbers below are measured, both by the lab's baseline run `experiments/core-byte-gpt-smoke/`
(`config.toml`, `results.json`): the parameter count and the training throughput of that one model on MPS.
Everything else is an estimate: no other model size or architecture has been measured.

**Baseline size (measured).** Vocabulary 256, context 256, $d=128$, 4 layers, 4 heads, MLP ratio 4, no
linear bias, tied embeddings, learned positions: $2\times32{,}768$ (token and position tables)
$+\ 4\times197{,}120$ (blocks) $+\ 256$ (final norm) $=854{,}272$ parameters, the count recorded in
`results.json` and asserted in closed form by `tests/test_models_gpt.py`.

**Throughput anchor (measured).** `results.json` records 16,384,000 tokens in 34.986 s, that is 468,296
tokens/s end to end at batch 64, evaluation included. Three executions reportedly ranged from 435k to
472k tokens/s; only the recorded one is on disk. Every tier-0 time below is tokens divided by 468,296,
times a cost factor.

**Cost factors (assumptions).** None of the factors below is measured. They come from FLOP ratios or are
plain guesses, and FLOP ratios may not predict wall time for a model this small, where per-step overhead
can dominate. They stand until `arch-context-scaling-bench` replaces them with measurements.

**Cost model.** Per block and per token, $24d^2$ FLOPs for weights plus $4nd$ for attention. At $n=256$,
$d=128$: $24d^2+8d^2=32d^2$. Cost doubles when $4nd=40d^2$, at $n=10d=1280$.

| Experiment | Tokens | Cost factor (assumed) | Wall time |
|---|---|---|---|
| `arch-position-extrapolation` | 4 arms × 3 seeds × 16M = 192M | 1, +10% for long evaluation | 410 s × 1.1 = 451 s ≈ 0.13 h |
| `arch-kv-sharing-cache` | 4 × 3 × 16M = 192M | 1, +15% for decode timing | 410 s × 1.15 = 472 s ≈ 0.13 h |
| `arch-moe-active-params` | 5 × 3 × 16M = 240M | 1 for dense (48M); 4.5 for the other four arms (192M) | 103 s + 1,845 s = 1,948 s ≈ 0.54 h |
| `arch-fixed-state-copy` | 4 × 3 × (16M + 8M) = 288M | 1 attention, 2 linear attention and retention, 10 SSM | 154 + 615 + 1,538 s = 2,306 s, +10% ≈ 0.7 h |
| `arch-context-scaling-bench` | 5 mixers × 6 lengths × 20 steps × 16,384 = 9.83M | bounded by 10 | 210 s, doubled for decode sweeps = 420 s ≈ 0.12 h |

Tier-0 total: about 1.6 hours, 0 USD (electricity not counted). An earlier draft of this file used an
illustrative 44K tokens/s and arrived at about 17 hours; that rate was not a measurement.

- *MoE factor 4.5 (assumed).* A dense-dispatch implementation evaluates all 8 experts:
  $8d^2+8\times16d^2=136d^2$ for weights, plus $8d^2$ for attention, over the baseline $32d^2$.
  Parameters: 7 extra feed-forward networks of 131,072 weights in each of 4 layers, plus 4 routers of
  1,024: $854{,}272+3{,}670{,}016+4{,}096=4{,}528{,}384$ total, 858,368 active (19%).
- *MoE and copy memory, 6 GB.* Expert activations: $16{,}384$ tokens × 8 experts × 512 units × 4 bytes
  = 268 MB per tensor, about 3 tensors kept for the backward pass in each of 4 layers = 3.2 GB, plus a
  2 GB allowance for the baseline, which is a placeholder: `results.json` records no memory figure. The
  unfused SSM state has the same size: $64\times256\times256\times16\times4$ bytes = 268 MB per tensor.
- *SSM factor 10 and linear-attention factor 2 (assumed).* Guesses for an unfused sequential scan and for
  the cumulative-sum form on MPS. They are the least reliable numbers in this file.
- *Scaling bench memory, 28 GB.* At 8,192 tokens, batch 2, 4 heads, one score tensor is
  $2\times4\times8192^2\times4$ bytes = 2.15 GB; the baseline attention keeps about 3 such tensors per
  layer for the backward pass, over 4 layers = 25.8 GB. The run must assert a hard cap (48 GB) and stop,
  not swap.
- *Equal state sizes in the copy experiment.* Linear attention and retention: 4 heads × $32\times32$
  = 4,096 floats per layer. Selective SSM with expansion 2 and state 16: $2\times128\times16$ = 4,096.

**Tier 1, `arch-hybrid-ssm-attention`.** Training FLOPs taken as 6 per parameter per token (2 forward, 4
backward): $6\times1.25\times10^8\times10^9=7.5\times10^{17}$ per arm, $2.25\times10^{18}$ for three
arms. Assumption, not sourced: one 24 GB consumer GPU sustains $3\times10^{13}$ FLOP/s in mixed precision,
giving 75,000 s = 20.8 h. Assumption, not sourced: 0.50 USD per GPU-hour, giving 10.4 USD. Memory:
weights, gradients and optimiser state at 16 bytes per parameter = 2 GB, plus activations estimated at
6 GB (batch 32 × 1,024 tokens × width 768 × 12 layers × about 10 tensors per layer × 2 bytes), with
margin: 12 GB.

**Tiers 2 and 3, for scale only.** With the same 6-FLOPs rule, the Mamba-3 comparison (1.5B parameters,
100B tokens [@lahoti2026mamba]) is $9\times10^{20}$ FLOPs per model, and the 8B, 3.5T-token study
[@waleffe2024empirical] is $1.7\times10^{23}$ FLOPs per model. Under an assumed $10^{14}$ FLOP/s per
data-centre GPU at an assumed 2 USD per hour, that is about 2,500 GPU-hours (5,000 USD) and 467,000
GPU-hours (930,000 USD) respectively. The first is a cloud budget; the second is out of scope. No
tier-0 or tier-1 result in this backlog is evidence about either regime.
