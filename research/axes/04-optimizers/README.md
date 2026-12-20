# Axis 04 — Optimizers

State of the art on the optimization algorithms used to train language models, written on 2026-12-20.
Scope: the update rules (SGD to Muon), the knobs around them (warmup, schedule, weight decay), optimizer-state
memory, and how to compare optimizers fairly.

Reading guide: a bracketed `@`-citation points at `papers.toml` or `repos.toml` in this directory. References are unverified
until `scripts/verify-refs` resolves them. Numbers tagged "local probe" were measured informally on this machine
while writing and are planning inputs, not results; every other number is the cited source's own.

The short version: AdamW is still the reference. Independent, equally tuned benchmarks put the best alternatives
(Muon, SOAP) at 1.1x to 1.4x fewer tokens than AdamW, not the 2x their papers claim, and the gap narrows as models
grow [@wen2025fantastic]. The lab's first job on this axis is therefore a well-tuned AdamW baseline, not a new
optimizer.

## Foundations

Notation: parameters $\theta$, loss $f$, stochastic gradient $g_t = \nabla f_t(\theta_{t-1})$, learning rate
$\eta_t$, weight decay $\lambda$. For a weight matrix, $W \in \mathbb{R}^{m \times n}$ with gradient $G_t$.

**SGD, momentum, RMSProp.** Plain SGD is $\theta_t = \theta_{t-1} - \eta_t g_t$. Momentum keeps a running sum
$b_t = \mu b_{t-1} + g_t$ and steps along $b_t$ (Nesterov variant: along $g_t + \mu b_t$). RMSProp divides the
gradient by the square root of an exponential moving average (EMA) of its square. These three are textbook
methods whose original sources are not in `papers.toml` (see "Gaps" below); Adam was built from the last two
[@kingma2014adam], and Adafactor's paper describes the shared "divide by the root of an EMA of squared gradients"
structure of RMSProp, Adam and Adadelta [@shazeer2018adafactor].

**Adam** [@kingma2014adam]. Two EMAs, both corrected for their zero initialisation:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}, \qquad
\theta_t = \theta_{t-1} - \eta_t \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}$$

The step is invariant to a diagonal rescaling of the gradient: multiplying one coordinate's gradient by a constant
leaves its update unchanged [@kingma2014adam]. State: two tensors the size of the model.

**L2 regularisation versus decoupled weight decay** [@loshchilov2017decoupled]. Adding $\lambda\theta$ to the
gradient (L2) and shrinking the weights directly (weight decay) are the same thing for SGD, up to a rescaling by
the learning rate, but not for Adam: with L2 the penalty passes through the $1/\sqrt{\hat v_t}$ scaling, so
coordinates with large gradients are regularised less. AdamW applies the decay outside the adaptive step:

$$\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1} \right)$$

The paper's evidence is that this makes the best weight decay roughly independent of the learning rate and improves
Adam's generalisation on image classification [@loshchilov2017decoupled]. Note that the shrink per step is
$\eta_t\lambda$, so in this form the decay follows the learning-rate schedule. The lab's baseline uses this form
through `torch.optim.AdamW`, with decay applied to tensors of two or more dimensions only (`src/llmlab/train.py`).

**Adafactor** [@shazeer2018adafactor]. For a matrix, keep only row and column sums of the squared-gradient EMA and
rebuild the full second moment as a rank-one product:

$$R_t = \beta_{2}R_{t-1} + (1-\beta_{2})\,(G_t^2)\mathbf{1}_m, \qquad
C_t = \beta_{2}C_{t-1} + (1-\beta_{2})\,\mathbf{1}_n^\top (G_t^2), \qquad
\hat V_t = \frac{R_t C_t}{\mathbf{1}_n^\top R_t}$$

This reduces state from $O(nm)$ to $O(n+m)$ per matrix. Three more pieces come with it: update clipping
$\hat U_t = U_t / \max(1, \mathrm{RMS}(U_t)/d)$ with $U_t = G_t/\sqrt{\hat V_t}$; an increasing decay rate
$\hat\beta_{2,t} = 1 - t^{-0.8}$, which removes the need for bias correction; and a step size relative to the
parameter's own scale, $\alpha_t = \max(\epsilon_2, \mathrm{RMS}(\theta_{t-1}))\,\rho_t$. Momentum is switched off
($\beta_1 = 0$) to avoid storing a first moment [@shazeer2018adafactor].

**LAMB** [@you2019large]. Adam's ratio $r_t = \hat m_t/(\sqrt{\hat v_t}+\epsilon)$, then a per-layer normalisation
so that each layer $i$ moves by a distance proportional to its own weight norm:

$$\theta^{(i)}_{t} = \theta^{(i)}_{t-1} - \eta_t\,
\frac{\phi(\lVert\theta^{(i)}_{t-1}\rVert)}{\lVert r^{(i)}_t + \lambda\theta^{(i)}_{t-1}\rVert}\,
\left(r^{(i)}_t + \lambda\theta^{(i)}_{t-1}\right)$$

with $\phi$ a clipping function. It was designed for very large batches, with square-root learning-rate scaling
and linear warmup [@you2019large].

**Lion** [@chen2023symbolic]. Found by program search. One state tensor, and every coordinate moves by the same
magnitude:

$$c_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
\theta_t = \theta_{t-1} - \eta_t\left(\mathrm{sign}(c_t) + \lambda\theta_{t-1}\right), \qquad
m_t = \beta_2 m_{t-1} + (1-\beta_2) g_t$$

Defaults are $\beta_1 = 0.9$, $\beta_2 = 0.99$. Because the sign update has a larger norm, the authors recommend a
learning rate 3-10x smaller and a weight decay 3-10x larger than AdamW's [@chen2023symbolic].

**Shampoo** [@gupta2018shampoo]. A full-matrix preconditioner over all $mn$ entries of a layer is too large to
store, so Shampoo keeps one matrix per dimension and applies them on each side:

$$L_t = L_{t-1} + G_t G_t^\top, \qquad R_t = R_{t-1} + G_t^\top G_t, \qquad
W_{t+1} = W_t - \eta\, L_t^{-1/4}\, G_t\, R_t^{-1/4}$$

The Kronecker product $L_t^{1/4} \otimes R_t^{1/4}$ approximates the full-matrix AdaGrad preconditioner. Memory is
$m^2 + n^2$ instead of $m^2n^2$, building the preconditioners costs $O(m^3+n^3)$, and the paper recomputes the
matrix roots only every 20-100 steps [@gupta2018shampoo].

**SOAP** [@vyas2024soap]. Shampoo with exponent $1/2$ is equivalent to running Adafactor in the eigenbasis of
Shampoo's preconditioner. SOAP keeps that basis ($Q_L$, $Q_R$, the eigenvectors of $L$ and $R$, refreshed every
few steps) and runs Adam inside it. In outline: rotate $G' = Q_L^\top G\, Q_R$, apply Adam's moment updates to
$G'$, rotate the step back. Because the second moment keeps updating between basis refreshes, SOAP degrades less
than Shampoo when the eigendecomposition is done rarely, and it adds one hyperparameter to Adam, the
preconditioning frequency [@vyas2024soap].

**Sophia** [@liu2023sophia]. A diagonal second-order method: precondition by an estimate $h_t$ of the Hessian
diagonal, refreshed every $k$ steps, and clip each coordinate's step:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad
h_t = \beta_2 h_{t-k} + (1-\beta_2)\hat h_t \ \ (\text{every } k \text{ steps}), \qquad
\theta_{t+1} = \theta_t - \eta_t\, \mathrm{clip}\!\left(\frac{m_t}{\max(\gamma h_t, \epsilon)},\, 1\right)$$

$\hat h_t$ comes from a Hutchinson estimator (one Hessian-vector product) or a Gauss-Newton-Bartlett estimator
(one extra gradient with labels sampled from the model). Where $h_t$ is tiny or negative the clip makes the step a
sign-of-momentum step [@liu2023sophia].

**Muon** [@muon] [@liu2025muon]. For a hidden weight matrix only: take the SGD-momentum update and replace it by
the nearest semi-orthogonal matrix, i.e. set all its singular values to 1.

$$B_t = \mu B_{t-1} + G_t, \qquad O_t = \mathrm{NS}_5(G_t + \mu B_t) \approx UV^\top
\ \text{ where } U S V^\top \text{ is the SVD of the input}, \qquad W_t = W_{t-1} - \eta_t\, O_t$$

$\mathrm{NS}$ is a Newton-Schulz iteration, which needs only matrix products: start from
$X_0 = M/\lVert M\rVert_F$ and iterate $X_k = aX_{k-1} + b\,(X_{k-1}X_{k-1}^\top)X_{k-1} +
c\,(X_{k-1}X_{k-1}^\top)^2X_{k-1}$ with $(a,b,c) = (3.4445, -4.7750, 2.0315)$ for 5 steps, momentum
$\mu = 0.95$ [@liu2025muon]. Embeddings, the output head, gains and biases are left to AdamW [@muon]. The
Moonshot variant adds decoupled weight decay and rescales the step by matrix shape so that its root-mean-square
matches AdamW's, which lets it reuse AdamW's learning rate and weight decay [@liu2025muon]:

$$W_t = W_{t-1} - \eta_t\left(0.2\,\sqrt{\max(m,n)}\; O_t + \lambda W_{t-1}\right)$$

**8-bit optimizer states** [@dettmers20218bit]. Keep the update rule, compress its state. Each state tensor is cut
into blocks of 2048 values; each block is divided by its own largest absolute value and every entry is stored as an
8-bit index into a non-linear ("dynamic") codebook that is dense near zero. At each step the state is decoded to
32 bits, updated, and re-encoded. Adam's state goes from 8 bytes to 2 bytes per parameter.

**Schedules.** The lab's baseline uses linear warmup followed by cosine decay to a floor,
$\eta_t = \eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})(1+\cos \pi p)$ with $p$ the post-warmup progress
(`learning_rate_at` in `src/llmlab/train.py`). The same shape is used by the benchmarks cited here: cosine to
5% of peak after 2k warmup steps [@liu2023sophia], and warmup over 10% of training then cosine to 10% of peak
[@zhao2024deconstructing].

## Founding papers

| Key | What it established | Why the lab needs it |
|---|---|---|
| [@kingma2014adam] | Bias-corrected first and second moment EMAs; per-coordinate step invariant to gradient rescaling. | Base of the baseline optimizer and of most variants below. |
| [@loshchilov2017decoupled] | L2 and weight decay differ under Adam; decoupling them gives AdamW. | Defines what `weight_decay` means in every lab config. |
| [@shazeer2018adafactor] | Factored second moment with sublinear memory; update clipping; analysis of instability without warmup. | First answer to "how to shrink optimizer state"; source for the warmup experiment. |
| [@gupta2018shampoo] | Kronecker-factored, per-dimension preconditioning with a regret bound. | Root of the matrix-preconditioned family that leads current benchmarks. |
| [@you2019large] | Layer-wise trust ratio on top of Adam; BERT at batch sizes up to 32k-64k. | Reference for per-layer update normalisation and large-batch behaviour. |
| [@dettmers20218bit] | 8-bit Adam/momentum states matching 32-bit results with block-wise dynamic quantization. | Second answer to "how to shrink optimizer state", orthogonal to Adafactor's. |

On the brief's question "why did AdamW become the standard?", the sourced parts of the answer are:

- On transformers, SGD is the one optimizer that is clearly worse, in best loss and in sensitivity to its
  hyperparameters; the adaptivity that matters most is on the last layer and on LayerNorm parameters
  [@zhao2024deconstructing].
- Decoupled decay removed the coupling between learning rate and regularisation strength
  [@loshchilov2017decoupled].
- No alternative has shown a large, tuning-robust gain: the measured advantage of the best ones is at most 1.4x in
  tokens and shrinks with model size [@wen2025fantastic].

Whether AdamW is also preferred for reasons the literature does not measure (mature implementations, decades of
accumulated recipes) is an open question, not a sourced fact.

## Recent advances

**Lion (2023).** Sign-of-momentum update, one state tensor. On language modelling the authors report lower
perplexity than AdamW for 110M-731M models on Wiki-40B and PG-19, and no perplexity difference on their large
internal setup; the abstract's wording for language tasks is "similar or better". Gains grow with batch size and
vanish below a batch size of 64 [@chen2023symbolic].

**Sophia (2023).** Clipped diagonal-Hessian preconditioning. Claim: the same validation loss as Adam in half the
steps, compute and wall-clock time on GPT models from 125M to 1.5B parameters, with the Hessian estimate costing
about 5% per step on average [@liu2023sophia].

**SOAP (2024).** Adam in Shampoo's eigenbasis. Claim: over 40% fewer iterations and over 35% less wall-clock time
than AdamW on 360M and 660M language models in the large-batch regime, and about 20% better than Shampoo on both
[@vyas2024soap].

**Muon (2024-2025).** Orthogonalised momentum for hidden matrices. Original evidence: a 1.35x faster record on the
GPT-2-small "speedrun" and a CIFAR-10 record cut from 3.3 to 2.6 A100-seconds; the writeup linked from the
repository estimates the extra FLOPs of Newton-Schulz at under 1% for typical language-model batch sizes
[@muon]. Scaled-up evidence: with weight decay and shape-aware scaling, about 52% of AdamW's training FLOPs for
the same loss on dense models from 399M to 1.5B non-embedding parameters, and a 3B/16B mixture-of-experts model
trained on 5.7T tokens; optimizer latency is put at 1-3% of the forward-backward pass [@liu2025muon]. Muon and
Adafactor both ship in the PyTorch 2.11 installed here (`torch.optim.Muon`, `torch.optim.Adafactor`), the former
with both the original and the "match AdamW's RMS" step scaling (local check of the installed package).

**Independent benchmarks (2024-2025).** Two studies re-ran the comparison with the tuning made equal:

- Zhao et al. sweep SGD, Adafactor, Adam, Lion and Sophia on 150M-1.2B autoregressive transformers. Except SGD,
  all reach comparable best loss and comparable robustness to hyperparameter choice; signed momentum (Signum)
  recovers Adam's behaviour; they recommend choosing on memory and ease of implementation
  [@zhao2024deconstructing].
- Wen et al. tune eleven optimizers (the abstract says ten) by coordinate descent, separately per regime, on
  130M-1.2B models trained for 1-8x the Chinchilla-optimal token count (taken as 20 tokens per non-embedding
  parameter; the scaling law itself belongs to axis 05, key `hoffmann2022training`). Findings: no speed-up above
  1.4x over tuned AdamW; matrix-based optimizers (Muon, SOAP, Kron) are consistently the fastest, about 1.3x under
  520M parameters and about 1.1x at 1.2B; Lion and Adam-mini track AdamW closely with less state; and at 1.2B Muon
  and SOAP no longer beat Nesterov AdamW significantly [@wen2025fantastic].

**AlgoPerf (2023-).** A standing benchmark rather than a paper result: fixed workloads, fixed hardware (4x A100
40 GB), wall-clock time to a validation target, and two rulesets, one where a submission declares a search space
for a fixed tuning budget and one where it must tune itself on the clock [@algoperf].

## Competing approaches

State per parameter and what each family costs. $P$ is the parameter count; a matrix is $m \times n$.

| Family | Examples | Optimizer state | Extra compute per step | What it buys |
|---|---|---|---|---|
| No adaptivity | SGD, momentum | 0 or $P$ | none | Cheapest; clearly worse on language models [@zhao2024deconstructing] |
| Diagonal adaptive | RMSProp, Adam, AdamW | $P$ to $2P$ | none | The reference [@kingma2014adam] [@loshchilov2017decoupled] |
| Reduced-state diagonal | Adafactor, Lion, 8-bit AdamW | $O(m+n)$ per matrix; $P$; $2P$ at 8 bits | small | Same loss with less memory, when tuned [@shazeer2018adafactor] [@chen2023symbolic] [@dettmers20218bit] |
| Layer-wise normalised | LAMB | $2P$ | one norm per layer | Stability at very large batch [@you2019large] |
| Diagonal second-order | Sophia | $2P$, same as AdamW | one Hessian estimate every $k$ steps | Curvature-aware clipping [@liu2023sophia] |
| Kronecker-factored | Shampoo, SOAP | at least $m^2+n^2$ per matrix, on top of any moments | matrix roots or eigendecompositions, amortised | Non-diagonal preconditioning [@gupta2018shampoo] [@vyas2024soap] |
| Orthogonalised | Muon | $P$ on the matrices it handles | 5 Newton-Schulz steps | Non-diagonal preconditioning with momentum-only state [@muon] [@liu2025muon] |

Local probe on the lab's 854,272-parameter model (MPS, batch 64 x context 256, 50 timed steps, random tokens,
not a recorded experiment):

| Optimizer (PyTorch 2.11 built-in) | State bytes | ms per training step |
|---|---|---|
| AdamW | 6,834,320 | 30.8 |
| SGD with Nesterov momentum | 3,417,088 | 28.8 |
| RMSProp | 3,417,232 | 30.1 |
| Adafactor | 45,200 | 44.9 |
| Muon on 16 hidden matrices + AdamW on the rest | 3,688,528 | 35.8 |

Two practical consequences for tier 0. First, Adafactor's state is 0.7% of AdamW's here, and Muon's is about half,
matching the table above. Second, `torch.linalg.eigh` and `torch.linalg.qr` are not implemented on MPS in this
PyTorch build, so Shampoo and SOAP need a CPU round trip for their decompositions; their wall-clock cost on this
machine is unknown until measured.

How the claims line up against independent measurements:

| Optimizer | Authors' claim | Independent measurement |
|---|---|---|
| Lion | Similar or better than Adam on language tasks; needs retuned lr and wd [@chen2023symbolic] | Comparable to Adam [@zhao2024deconstructing]; tracks AdamW closely, gap to AdamW widens with model size, best wd 0.6 against AdamW's 0.1 [@wen2025fantastic] |
| Sophia | 2x over Adam, 125M-1.5B [@liu2023sophia] | Does not beat Signum [@zhao2024deconstructing]; no significant speed-up under 0.5B [@wen2025fantastic] |
| SOAP | Over 40% fewer steps, over 35% less time than AdamW [@vyas2024soap] | About 1.3x in tokens under 520M, about 1.1x at 1.2B; the original claim is described as the closest to what was observed [@wen2025fantastic] |
| Muon | 1.35x on a 124M speedrun [@muon]; about 52% of AdamW's FLOPs at 399M-1.5B [@liu2025muon] | Best at 1x Chinchilla, about 1.4x at 0.1B and about 1.1x at 1.2B; overtaken by SOAP at high data-to-model ratios [@wen2025fantastic] |

## Known limits and controversies

The disputes below are recorded with both sides. This review does not pick a winner; the lab's own small-scale
runs cannot settle any of them (see `does_not_show` in `backlog.toml`).

**1. How large is the gain of new optimizers over AdamW?**
Papers proposing Sophia, SOAP, Muon and others report 1.4x to 2x. Wen et al. argue that many 2x results reflect a
weak baseline: tuning the learning rate alone in the widely reused GPT-3-style recipe yields up to 2x on a 100M
model, and common practice keeps learning rate and weight decay fixed across optimizers although their optima
differ [@wen2025fantastic]. The authors of the disputed papers did describe baseline tuning: Sophia's baselines
were grid-searched with the peak learning rate pushed close to the divergence threshold [@liu2023sophia], and the
Muon scaling study grid-searched AdamW and then reused its hyperparameters for Muon [@liu2025muon]. So the
disagreement is about what counts as sufficient tuning, not about whether tuning was attempted.

**2. Sophia.** Claim: 2x [@liu2023sophia]. Wen et al. find no significant speed-up under 0.5B parameters and
attribute the original result to the code base's data loader not fully randomising data order, which lowered the
best AdamW learning rate there; they also note Sophia slightly overtakes AdamW as model or data size grows
[@wen2025fantastic]. Zhao et al. report it does not outperform signed momentum [@zhao2024deconstructing].

**3. Muon at scale.** Claim: about 2x compute efficiency up to 1.5B, plus a production-size model trained with
it [@liu2025muon]. Counter-evidence: about 1.1x at 1.2B and a fitted scaling law that extrapolates to Muon being
worse than AdamW at 7B parameters in the 1x Chinchilla regime [@wen2025fantastic]. That last point is an
extrapolation from fits on models up to 1.2B, not a measurement. Muon's own authors list open problems: models
pre-trained with AdamW fine-tune poorly with Muon and vice versa, and non-matrix parameters still need AdamW
[@liu2025muon].

**4. Do matrix-based optimizers beat scalar ones at all?** Zhao et al. find every non-SGD optimizer comparable,
but did not test Muon or SOAP and say non-diagonal methods may be needed for further gains
[@zhao2024deconstructing]. Wen et al. find matrix-based methods consistently ahead [@wen2025fantastic]. A
concurrent benchmark by Semenov et al. (not in `papers.toml`, described here only through Wen et al.'s account)
finds the opposite ordering, with AdEMAMix and Mars ahead of Muon; Wen et al. attribute the difference to batch
size and tuning method [@wen2025fantastic]. The question is open.

**5. When is a comparison valid?** Loss curves of two optimizers can cross several times during learning-rate
decay, so a ranking read off an intermediate checkpoint can be the reverse of the final one, and the best
optimizer changes with the data-to-model ratio [@wen2025fantastic]. AlgoPerf answers the same problem by fixing
the target and the hardware and by charging tuning to the algorithm [@algoperf]. Jordan's position, in the
writeup linked from the Muon repository, is different again: trust results from a competitive, repeatedly
attacked training task, because a stale baseline gets corrected by the next record [@muon]. These are three incompatible standards of evidence, and a claim that meets
one may fail another.

**6. Hyperparameter sensitivity is itself a result.** In Wen et al.'s AdamW sweep on the 130M model, halving the
warmup setting from 1000 to 500 or raising the learning rate from 0.016 to 0.032 turns a loss of about 3.53 into
one above 7.4, i.e. a diverged run [@wen2025fantastic]. Adafactor's authors observed the same pattern earlier:
with slow second-moment decay ($\beta_2 = 0.999$) and no warmup, the Transformer baseline collapses
[@shazeer2018adafactor]. Zhao et al., in contrast, find weight decay and warmup length to have small effects for
non-SGD optimizers (at most 0.02 in validation loss), in runs with weight decay 0 by default
[@zhao2024deconstructing], whereas Wen et al. call
non-zero weight decay essential for every optimizer [@wen2025fantastic]. The two studies disagree on weight
decay and this review does not resolve it.

**7. Limits of the memory-reduction methods.** 8-bit optimizers need a modified ("stable") embedding layer to
match 32-bit results on language tasks, save nothing on activation memory, and the paper reports poorly
understood instabilities above 1B parameters [@dettmers20218bit]. The reference implementation does not yet
support Apple Metal for 8-bit optimizers [@bitsandbytes]. Lion still stores a full momentum tensor
[@chen2023symbolic]. LAMB's headline result trades accuracy for speed: the 76-minute BERT run scores below the
plain 32k-batch run [@you2019large].

**8. Limits of the original results.** Shampoo's experiments stop at models of 13.5M parameters or fewer
[@gupta2018shampoo]; the reference SOAP code is described by its authors as preliminary, without low-precision
or distributed support, a statement taken from their repository README, which is not in `repos.toml`.

**Gaps in this review (bound of 12 papers).** No primary source is listed for SGD, momentum, RMSProp or AdaGrad;
none for learning-rate schedules as a topic of their own (cosine restarts, schedule-free methods, warmup theory);
none for learning-rate-free methods; the AlgoPerf paper and the earlier cross-domain optimizer benchmarks are
represented only by the AlgoPerf repository. The brief's question "how to adapt an optimizer to a particular
architecture" is answered only in part, by the per-parameter-group evidence above (Muon for hidden matrices,
adaptivity for the last layer and LayerNorm); it remains an open question.

## Experiments

Six proposals are in `backlog.toml`; five run on this machine. None has been run. In dependency order:

1. `opt-adamw-weak-baseline` — tune the lab's AdamW baseline first. Every later comparison is against this.
2. `opt-family-equal-budget` — seven optimizers, 16 tuning trials each: the brief's deliverable in miniature.
3. `opt-warmup-beta2-schedule` — when does warmup matter, and does it interact with $\beta_2$?
4. `opt-state-memory-8bit` — state bytes against loss for 8-bit AdamW, Lion and Adafactor.
5. `opt-matrix-budget-crossing` — Muon and SOAP against AdamW at four token budgets; token speed-up,
   wall-clock speed-up, and whether rankings flip during a run.
6. `opt-muon-124m-replication` (tier 1) — one point of the disputed Muon claim at 124M parameters.

Shared rules, taken from the controversies above: the same number of tuning trials per optimizer; rankings read
only at the end of a full schedule; at least 3 seeds before calling a difference real; diverged runs counted, not
dropped. Sophia is deliberately absent: two independent benchmarks found no gain at the scales tested
[@zhao2024deconstructing] [@wen2025fantastic], and it needs an extra Hessian estimate pass.

A caveat that applies to all tier 0 runs: the corpus is about 1 MB, so 16.4M tokens is roughly 16 passes over it.
A larger corpus from the data axis would make the budget experiments cleaner.

## Reference implementations

| Key | What to use it for | Caveat |
|---|---|---|
| [@muon] | Original Muon; parameter-group split (hidden matrices to Muon, the rest to AdamW); defaults lr 0.02, momentum 0.95, 5 Newton-Schulz steps. | Step scaling differs from the Moonshot variant; PyTorch 2.11 exposes both. |
| [@algoperf] | Benchmark protocol and rules; JAX and PyTorch workloads. | Built for 4x A100; a design reference for the lab, not something tier 0 or 1 can score on. |
| [@pytorch-optimizer] | Cross-checking the lab's own Lion, LAMB, Sophia, Shampoo and SOAP against a second implementation. | A third-party collection: check each optimizer against its paper and check its licence note, since a few entries are non-commercial. |
| [@bitsandbytes] | Reference 8-bit Adam/AdamW. | 8-bit optimizers are listed as planned, not available, on Apple Metal; usable from tier 1 up. |

Built into the installed PyTorch 2.11 and usable today on MPS (local probe): SGD, RMSprop, Adam, AdamW,
Adafactor, Muon. Lion is a few lines and should be written in the lab with a test against [@pytorch-optimizer].

## Metrics

| Metric | Definition | Brief item |
|---|---|---|
| Final validation loss | Mean cross-entropy in nats per token on the held-out split at the end of the full schedule; also in bits. | Final perplexity (perplexity = exp of this loss) |
| Token speed-up | Tokens AdamW needs to reach the optimizer's final loss, from a fit of AdamW loss against tokens, divided by tokens the optimizer used [@wen2025fantastic]. | Convergence |
| Wall-clock speed-up | Token speed-up divided by the ratio of measured seconds per step. | Training throughput |
| Loss curves | Train and validation loss at fixed token counts; compared only between runs with the same schedule length. | Loss curves |
| Sensitivity curve | Final loss against learning rate (and against each other swept hyperparameter), per optimizer [@zhao2024deconstructing]. | Stability |
| Divergence rate | Share of runs ending in a non-finite loss or above the unigram baseline. | Stability |
| Gradient norm | Global L2 norm before clipping, and the share of steps where clipping is active. | Gradient norms |
| Update RMS | Root-mean-square of the applied step per parameter group, the quantity Muon's scaling is designed to equalise [@liu2025muon]. | Stability |
| Optimizer state bytes | Sum of element count times element size over the optimizer's state tensors. | Memory consumption |
| Seed spread | Standard deviation of final validation loss over seeds; a difference below it is not reported as a difference. | (all) |

## Skills required

- Stochastic optimisation: convergence of SGD, preconditioning, the AdaGrad family and regret bounds, enough to
  read [@gupta2018shampoo] and [@kingma2014adam].
- Numerical linear algebra: matrix roots, eigendecomposition, the polar factor $UV^\top$ and Newton-Schulz
  iterations; behaviour of all of these in 32-bit and 16-bit floats.
- Second-order information without the Hessian: Hessian-vector products and Gauss-Newton estimators
  [@liu2023sophia].
- PyTorch optimizer engineering: subclassing `torch.optim.Optimizer`, parameter groups, state dictionaries,
  writing an update rule that can be tested against a closed form.
- Quantization basics for the 8-bit state experiment [@dettmers20218bit].
- Experimental design: equal tuning budgets, search-space choice, seeds, and reading a ranking only at the end of
  a schedule [@wen2025fantastic] [@algoperf].
- MPS specifics: missing linear-algebra operators, CPU fallbacks, synchronising before timing.

## Compute and cost

All numbers below are estimates. Two measured inputs anchor tier 0:

- The baseline run in `experiments/core-byte-gpt-smoke/results.json`: 854,272 parameters, 1000 steps of
  64 x 256 = 16,384 tokens, so 16,384,000 tokens in 37.6 s including four evaluations. Rounded to **38 s per
  run**.
- The local probe above for relative step cost: Adafactor 44.9 / 30.8 = 1.46x AdamW, Muon 35.8 / 30.8 = 1.16x.

Assumptions that are not measured: SOAP costs 3x an AdamW step on this machine (its decompositions must leave
MPS); the PyTorch-level 8-bit quantizer costs 2x; process memory is about 2 GB for every tier 0 run (the model and
its optimizer state are under 20 MB; the rest is the runtime).

| Experiment | Runs | Tokens | Wall-clock arithmetic | Estimate |
|---|---|---|---|---|
| `opt-adamw-weak-baseline` | 6 lr x 3 wd x 3 seeds = 54 | 54 x 16,384,000 = 884,736,000 | 54 x 38 s = 2,052 s | 0.6 h |
| `opt-family-equal-budget` | 7 optimizers x (16 trials + 2 extra seeds) = 126 | 126 x 16,384,000 = 2,064,384,000 | 5 x 18 x 38 s + 18 x 38 s x 1.46 + 18 x 38 s x 1.16 = 3,420 + 999 + 793 = 5,212 s | 1.5 h |
| `opt-warmup-beta2-schedule` | 4 x 2 x 3 x 2 x 3 seeds = 144 | 144 x 16,384,000 = 2,359,296,000 | 144 x 38 s = 5,472 s | 1.6 h |
| `opt-state-memory-8bit` | 5 arms x 3 seeds + 2 x 8 lr trials = 31 | 31 x 16,384,000 = 507,904,000 | 25 x 38 s + 6 x 76 s = 1,406 s | 0.5 h |
| `opt-matrix-budget-crossing` | 3 optimizers x 4 budgets x 3 seeds + 2 x 8 lr trials | 9 x (250+500+1000+2000) x 16,384 + 16 x 16,384,000 = 552,960,000 + 262,144,000 = 815,104,000 | AdamW 11.25 run-equivalents x 38 s + Muon 19.25 x 38 s x 1.16 + SOAP 19.25 x 38 s x 3 = 428 + 849 + 2,195 = 3,472 s | 1.0 h |

Tier 0 total: about 5.2 hours and 6.6 billion byte-tokens, at no marginal cost.

`opt-muon-124m-replication` (tier 1, one consumer GPU with 24 GB):

- Tokens: 2 optimizers x (4 trials x 0.625B + 2 seeds x 2.5B) = 2 x 7.5B = 15B.
- Throughput: **assumed** 50,000 tokens/s for a 124M-parameter model with mixed precision. This is a planning
  assumption, not a measurement or a sourced figure; measure it before committing.
- Time: 15e9 / 5e4 = 300,000 s = 83 h.
- Memory: weights, gradients and AdamW state at 32 bits are 16 bytes x 124M = 2.0 GB; the rest is activations and
  depends on batch size. 16 GB is a budget chosen to fit a 24 GB card, not a derived requirement.
- Cost: **assumed** rental rate of 0.50 USD per GPU-hour, so 83 x 0.50 = 42 USD. The rate is an assumption; on an
  owned GPU the marginal cost is electricity.

Tiers 2 and 3 have no backlog entry, on purpose. The studies that actually decide this axis's controversies are
out of reach: Wen et al.'s largest setting is a 1.2B model at 8x Chinchilla, i.e. about 20 x 1.2e9 x 8 = 192B
tokens for one run, repeated per optimizer and per hyperparameter setting [@wen2025fantastic]; the Muon scaling
study trains five models on 8.9B to 38.9B tokens each, twice, after a grid search [@liu2025muon]. The lab can
reproduce the mechanisms and the protocol at tier 0 and one published data point at tier 1. It cannot arbitrate
the disputed claims above 1B parameters.
