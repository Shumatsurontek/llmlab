# Axis 05 — Scaling laws

How loss depends on parameters, data and compute; how to allocate a budget between them; and how far a law
fitted on small models can be trusted. Every reference below is **unverified** until `scripts/verify-refs`
resolves it. Exponents and coefficients quoted here were read in the cited source; envelope numbers are estimates.

## Foundations

**Notation.** $N$ parameters, $D$ training tokens, $C$ training compute in FLOPs, $L$ held-out cross-entropy in
nats per token. Training compute is approximated by $C \approx 6ND$ (forward plus backward pass)
[@kaplan2020scaling] [@hoffmann2022training]; inference costs about $2N$ FLOPs per token [@sardana2024beyond]
[@snell2024scaling]. Kaplan et al. count only non-embedding parameters and compute; Hoffmann et al. count all of
them, and the difference matters at small scale [@pearce2024reconciling].

**Single-variable power laws.** When only one resource limits performance [@kaplan2020scaling]:

$$L(N) = \left(\frac{N_c}{N}\right)^{\alpha_N},\qquad L(D) = \left(\frac{D_c}{D}\right)^{\alpha_D},\qquad
L(C_{\min}) = \left(\frac{C_c}{C_{\min}}\right)^{\alpha_C}$$

with reported fits $\alpha_N \approx 0.076$, $\alpha_D \approx 0.095$, $\alpha_C \approx 0.050$, and a joint form

$$L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\alpha_N/\alpha_D} + \frac{D_c}{D}\right]^{\alpha_D}$$

from which the paper derives $D \propto N^{0.74}$ to avoid an overfitting penalty and a compute-optimal size
$N \propto C_{\min}^{0.73}$ [@kaplan2020scaling]. These forms have no irreducible-loss term.

**Additive form with an irreducible loss.** Hoffmann et al. model the loss as [@hoffmann2022training]

$$\hat L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

where $E$ is the loss of an ideal model on the data distribution, the second term is the cost of finite capacity
and the third the cost of finite training. Minimising under the constraint $6ND = C$ gives the stationarity
condition $\alpha A N^{-\alpha} = \beta B D^{-\beta}$ and hence [@hoffmann2022training]

$$N_{opt}(C) = G\left(\frac{C}{6}\right)^{a},\quad D_{opt}(C) = G^{-1}\left(\frac{C}{6}\right)^{b},\quad
a = \frac{\beta}{\alpha+\beta},\quad b = \frac{\alpha}{\alpha+\beta},\quad
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha+\beta}}$$

Along that frontier the reducible loss is itself a power law, $L^{*} - E \propto C^{-\gamma}$ with
$\gamma = \alpha\beta/(\alpha+\beta)$ [@pearce2024reconciling]. Dividing the two optima gives
$D_{opt}/N_{opt} = G^{-2}(C/6)^{b-a}$: the tokens-per-parameter ratio is constant in compute only if
$\alpha = \beta$. The "equal scaling" rule is therefore a statement about two fitted exponents being close,
not a structural property of the form.

**Fitting.** The parameters $(A, B, E, \alpha, \beta)$ are estimated by minimising a Huber loss ($\delta = 10^{-3}$)
between predicted and observed log-loss with L-BFGS, started from a grid of initialisations
[@hoffmann2022training]. The estimate is sensitive to the reduction (sum or mean), the stopping tolerance and the
initialisation [@besiroglu2024chinchilla] [@li2025misfitting].

**Over-training reparametrisation.** With the token multiplier $M = D/N$, the same family can be written
[@gadre2024language]

$$L(C, M) = E + \left(aM^{\eta} + bM^{-\eta}\right)C^{-\eta},\qquad
\mathrm{Err}(L) = \epsilon - k\,e^{-\gamma L}$$

the first for loss at any amount of over-training (one exponent $\eta$, a prefactor that depends on $M$), the
second mapping loss to average downstream top-1 error.

**Repeated data.** When $U_D$ unique tokens are repeated $R_D$ times, the data term uses effective tokens
[@muennighoff2023scaling]

$$D' = U_D + U_D R_D^{*}\left(1 - e^{-R_D/R_D^{*}}\right)$$

where $R_D^{*}$ is a fitted constant: repetitions are worth almost as much as new data while $R_D \ll R_D^{*}$ and
nothing beyond it.

**Inference-aware allocation.** For a target loss $\ell$ and $D_{inf}$ tokens served over the model's life
[@sardana2024beyond]:

$$(N^{*}, D_{tr}^{*}) = \arg\min_{N, D_{tr}\,:\,L(N, D_{tr}) = \ell}\; 6ND_{tr} + 2ND_{inf}$$

**Pretraining versus test-time compute.** Comparing a model with $M$ times more parameters against the small model
with extra sampling, the small model may spend its inference compute multiplied by
$M + 3\,(D_{pre}/D_{inf})(M - 1)$ at equal total FLOPs [@snell2024scaling].

**Metric-induced "emergence".** If per-token loss follows $L_{CE}(N) = (N/c)^{\alpha}$ with $\alpha < 0$, the
per-token success probability is $e^{-L_{CE}(N)}$ and exact match on a target of $T$ tokens is about
$\exp\left(-T\,(N/c)^{\alpha}\right)$: a smooth power law becomes a sharp sigmoid in $\log N$ as $T$ grows
[@schaeffer2023are].

## Founding papers

- **Kaplan et al. (2020).** Transformers from 768 to 1.5 billion non-embedding parameters trained on WebText2;
  loss follows power laws with trends spanning more than seven orders of magnitude, depends only weakly on depth
  versus width at fixed $N$, and the compute-optimal policy puts most extra compute into model size
  ($N \propto C_{\min}^{0.73}$) [@kaplan2020scaling].
- **Hoffmann et al. (2022).** Over 400 models from 70 million to over 16 billion parameters on 5 to 500 billion
  tokens. Three estimation procedures (envelope of training curves, IsoFLOP profiles, parametric fit) give
  $a = 0.50$, $0.49$ and $0.46$, i.e. tokens should grow about as fast as parameters. The parametric fit is
  reported as $\alpha = 0.34$, $\beta = 0.28$, $E = 1.69$, $A = 406.4$, $B = 410.7$. The paper notes that many of
  Kaplan's runs were below 100 million parameters, and that the compute-loss frontier is curved at large budgets
  [@hoffmann2022training].

The two papers disagree by a factor that compounds with scale: at fixed compute, 0.73 versus 0.50 changes the
recommended model size by orders of magnitude a few decades above the fitted range. The disagreement is the
subject of the next section.

## Recent advances

- **The Chinchilla parametric fit was not converged.** Refitting data reconstructed from the paper's Figure 4
  gives $L = 1.8172 + 482.01/N^{0.3478} + 2085.43/D^{0.3658}$, hence $a \approx 0.51$, consistent with the paper's
  other two approaches. The published intervals for $a$ (0.454 to 0.455) would need on the order of 600,000 runs;
  the cause, confirmed by an original author, was a Huber loss averaged rather than summed, which made L-BFGS stop
  early [@besiroglu2024chinchilla].
- **Kaplan versus Chinchilla is mostly training procedure.** With models of 5M to 901M parameters on RefinedWeb,
  the exponent goes from 0.835 (Kaplan's setup reproduced) to 0.706 (counting last-layer FLOPs), 0.602 (warmup
  scaled with run length), 0.571 (cosine decay) and 0.497 (learning rate, batch size and AdamW $\beta_2$ tuned per
  model size). Learning-rate decay, Hoffmann's own suggested explanation, is not the main cause. $\beta_2 = 0.95$
  is suboptimal at small batch sizes [@porian2024resolving].
- **…and partly parameter counting.** Writing total parameters as $N_T = N_{\setminus E} + \omega N_{\setminus E}^{1/3}$
  and simulating the Chinchilla law over Kaplan's model sizes yields a local exponent of 0.74 to 0.78 in
  non-embedding units. The relation is not a power law at small $N$; a fitted exponent there is a local slope
  [@pearce2024reconciling].
- **Extrapolation has been demonstrated, under conditions.** A law fitted on four configurations of 11M to 411M
  parameters with $M$ between 20 and 640 predicted the loss of a 1.4B model trained on 900B tokens within 0.7%
  relative error from runs costing about 300 times less compute, and the loss of a near compute-optimal 6.9B
  model with the same relative error. The small configurations came out of a 435-model grid search
  [@gadre2024language].
- **Repeated data.** Over 400 models of 10M to 9B parameters: up to about 4 epochs costs almost nothing compared
  with unique data, with a fitted $R_D^{*} \approx 15$; under a data limit, the optimum moves to smaller models
  trained for more epochs [@muennighoff2023scaling].
- **Inference changes the optimum.** With large expected inference volume the cost-optimal model is smaller and
  trained longer than Chinchilla-optimal. In 47 runs of 150M to 6B parameters, loss keeps falling up to 10,000
  tokens per parameter, but coefficients fitted only at ordinary ratios overestimate the value of additional data
  in that regime [@sardana2024beyond].
- **Test-time compute.** On MATH with PaLM 2-S*, allocating test-time compute per prompt beats best-of-N with about
  4 times less compute, and in a FLOPs-matched comparison a small model with search or revision is preferable to a
  roughly 14 times larger model on easy and intermediate questions, but not on the hardest ones
  [@snell2024scaling].
- **Fitting is under-specified across the literature.** Of 51 surveyed papers, 23 do not describe the fitting
  optimisation and 15 do not say how FLOPs or parameters are counted; refits show the recommended allocation
  moving with the loss, the optimiser and notably the initialisation of the fit. The survey proposes a reporting
  checklist [@li2025misfitting].
- **Data quality.** A study of over 2,000 runs (100M to 8B parameters) on 23 curated datasets reports that
  deduplication, heuristic filtering and LLM rewriting change exponents as well as coefficients, and that the
  compute-optimal tokens-per-parameter ratio varies by orders of magnitude across interventions
  [@ardalani2026how]. Only the abstract was read for this review.

## Competing approaches

| Question | Approach | Functional form | Main weakness |
|---|---|---|---|
| Shape of the law | Pure power laws [@kaplan2020scaling] | $L = (X_c/X)^{\alpha_X}$, joint $L(N, D)$ | No irreducible loss; a straight line in log-log hides curvature |
| | Additive with offset [@hoffmann2022training] | $E + A N^{-\alpha} + B D^{-\beta}$ | Five correlated parameters; fit is fragile [@besiroglu2024chinchilla] |
| | Compute and multiplier [@gadre2024language] | $E + (aM^{\eta} + bM^{-\eta})C^{-\eta}$ | One shared exponent is an assumption, checked on three datasets |
| Estimating the optimum | Envelope of training curves [@hoffmann2022training] | Lowest loss per FLOP over checkpoints | Intermediate checkpoints depend on the schedule |
| | IsoFLOP profiles [@hoffmann2022training] | Minimum over $N$ at fixed $C$ | Needs many runs per budget; resolution set by the size grid |
| | Parametric fit [@hoffmann2022training] | Fit all $(N, D, L)$ points | Sensitive to loss, initialisation, stopping [@li2025misfitting] |
| What is optimised | Training compute [@hoffmann2022training] | $\min L$ s.t. $6ND = C$ | Ignores serving cost |
| | Training plus inference [@sardana2024beyond] | $\min 6ND_{tr} + 2ND_{inf}$ s.t. $L = \ell$ | Needs a forecast of inference volume |
| | Fixed unique data [@muennighoff2023scaling] | Effective tokens $D'$ | Fitted decay constants are corpus-specific |
| | Parameters versus test-time compute [@snell2024scaling] | FLOPs exchange rate | Depends on a verifier and on question difficulty |

The practical choice for this lab is the additive form fitted with a converged optimiser and bootstrap intervals,
cross-checked by IsoFLOP minima on the same runs. The pure power law is kept only as a diagnostic: if it fits as
well as the additive form over the lab's range, the data do not identify $E$ and no statement about asymptotes
should be made.

## Known limits and controversies

**How far a fit on 1M–100M parameters can be extrapolated.** This is the question that decides what the axis can
claim, so the position is stated explicitly:

| Step from the lab's grid | Factor in compute | Status |
|---|---|---|
| Inside the grid (0.08M–85M, $3\times10^{14}$–$3\times10^{16}$ FLOPs) | interpolation | Usable once residuals and intervals are reported |
| Held-out runs at $10^{17}$ FLOPs | 3× to 10× | Claimed only with the measured error (`scale-heldout-compute-extrapolation`) |
| 100M parameters at 20 tokens per parameter ($1.2\times10^{18}$ FLOPs) | 40× | A single validating run is affordable; the prediction is registered before it |
| 1B parameters at 20 tokens per parameter ($1.2\times10^{20}$ FLOPs) | 4000× | Conjecture. Beyond any range validated in the literature read here |

The strongest positive evidence is a 300× extrapolation in compute (an over-trained 1.4B model) and a prediction
for a model about 17× larger than the largest fitted one (6.9B against 411M) [@gadre2024language]. It was obtained with a smallest model of 11M parameters, subword tokens,
web-scale corpora and configurations selected by a large grid search. The lab's grid is weaker on each count, and
four mechanisms are known to bend a small-scale fit:

1. Fixed warmup and untuned learning rate, batch size and $\beta_2$ bias the exponent upward at small scale, from
   about 0.5 to 0.6–0.8 in the cited reproduction [@porian2024resolving].
2. Embedding parameters are a non-negligible share of small models, which makes the relation non-power-law and
   the fitted exponent local [@pearce2024reconciling]. In the lab's byte-level family the embedding tables are
   30.6% of the 0.08M model, 7.7% of the 0.85M baseline and under 1.1% from 17.9M upward (closed-form count), so
   the two smallest sizes are the exposed ones.
3. The frontier is curved: Hoffmann et al. observe it at large budgets, and fits made at ordinary
   tokens-per-parameter ratios overestimate the value of data at extreme ratios [@hoffmann2022training]
   [@sardana2024beyond].
4. There is no consensus on how many orders of magnitude a fitted law can be projected, and most published
   studies train below 1B parameters themselves [@li2025misfitting].

Consequence: exponents measured at tier 0 are reported as local slopes with their range of validity. Coefficients
and $E$ are specific to a corpus and a tokenizer and are never transferred; a loss in nats per byte is not
comparable with a loss in nats per subword token.

**Other open controversies.**

- *Is 0.5 a law?* The exponent near 0.5 has been recovered on two further corpora after correcting procedure
  [@porian2024resolving], and by a converged refit of the original data [@besiroglu2024chinchilla]. It still
  rests on $\alpha \approx \beta$, an empirical coincidence in the additive form (see Foundations), and the claim
  that data interventions move the exponents [@ardalani2026how] would make it corpus-dependent.
- *Published uncertainty.* The Chinchilla intervals were wrong by roughly a factor of 50 in width
  [@besiroglu2024chinchilla]; over half of surveyed papers describe their fitting procedure not at all or only
  partially [@li2025misfitting]. An exponent without an interval and a described fit is not evidence.
- *Emergence.* Sharp, unpredictable jumps can be fully explained by a nonlinear or discontinuous metric, too few
  test examples to resolve small models, and too few large models sampled [@schaeffer2023are]. This shows such
  jumps *can* be artefacts, not that every reported one is; a real change in per-token loss remains possible and
  is what `scale-metric-induced-emergence` is designed to detect.
- *Loss versus capability.* Scaling laws predict held-out loss. One study maps loss to average downstream error
  with a fitted curve [@gadre2024language]; whether that mapping holds per task is an open question for this
  review (a 2025 meta-analysis that disputes it was left out because of the 12-paper bound).
- *Test-time compute as a substitute for parameters.* The reported gains vanish on the hardest questions and
  depend on the ratio of inference to pretraining tokens [@snell2024scaling]; the exchange rate is not a constant.

**Open questions with no source found.** Whether byte-level models share the exponents measured with subword
tokens. Whether MPS numerics (no CUDA, fp32) change the measured loss at the precision a fit needs. Both are
answered, for this lab only, by the first grid.

## Experiments

Six experiments are specified in `backlog.toml`, all at tier 0. Suggested order:

| id | What it tests | Depends on |
|---|---|---|
| `scale-fit-procedure-replication` | The fitting code reproduces a known fitting failure and its fix; gate before any training | public data only |
| `scale-isoflop-byte-grid` | Family of 8 sizes × 5 budgets; exponent $a$ by IsoFLOP and parametric fit | a byte corpus ≥ 2 GB (axis 01), a learning-rate rule per size (axis 04) |
| `scale-heldout-compute-extrapolation` | Error of the fitted law 3× and 10× beyond the fitted compute | the grid |
| `scale-noise-shifts-optimal-ratio` | Whether corrupting data moves the compute-optimal ratio | the grid |
| `scale-metric-induced-emergence` | Whether a sharp exact-match curve is predicted by a smooth per-token loss | synthetic task |
| `scale-testtime-vs-parameters` | Small model plus verified sampling against a 13.8× larger model at matched FLOPs | models of the previous experiment |

Design rules taken from the literature: each cell is its own run with a cosine schedule ending at its horizon and
warmup proportional to its length [@porian2024resolving]; total parameters and total FLOPs are counted and the
convention is stated [@pearce2024reconciling]; data are single-epoch, because repetition changes the data term
[@muennighoff2023scaling]; the fit is reported with the checklist of [@li2025misfitting].

Not covered by the six: scaling under repeated data, and the mapping from loss to downstream error.

## Reference implementations

- [@resolving-scaling-law-discrepancies] — per-run results and fitting code for 5M–901M models (MIT). First
  dataset to fit, because it overlaps the lab's size range.
- [@mlfoundations-scaling] — evaluations of the 104-model testbed and notebooks for the over-training law (MIT).
- [@kyo-takano-chinchilla] — independent implementation of the parametric fit and budget allocation (Apache-2.0),
  used as a cross-check of the lab's fit.
- [@analyzing-chinchilla] — reconstructed Chinchilla points and the refit notebook; no licence file found, so
  read-only.

The lab's own training path is `src/llmlab` (decoder-only GPT on bytes, bounded runs, immutable results); the
scaling grid adds configurations, not a new trainer.

## Metrics

- **Validation loss** in nats per byte and bits per byte, on a fixed held-out split, final checkpoint of each run.
- **Reducible loss** $L - E$, with $E$ and its interval; a fit that cannot bound $E$ is reported as such.
- **Exponents** $\alpha$, $\beta$, $a = \beta/(\alpha+\beta)$ with bootstrap 80% intervals over runs, and the
  location of each IsoFLOP minimum.
- **Extrapolation error**: relative error of predicted loss on held-out runs, as a function of the factor beyond
  the fitted range.
- **Fit quality**: residuals per cell, in log-loss; comparison of the additive form against a pure power law.
- **Seed variance** of the loss at fixed $(N, D)$, which sets the smallest effect a fit can resolve.
- **Reporting checklist** items: functional form, parameter and FLOP counting convention, hyperparameter
  selection, checkpoints used, fitting loss, optimiser, initialisation grid [@li2025misfitting].
- **Emergence diagnostics**: per-token cross-entropy, exact match and token edit distance on the same outputs
  [@schaeffer2023are].
- **Test-time trade**: accuracy at matched total FLOPs, per difficulty bin defined by the small model's pass@1
  [@snell2024scaling].

## Skills required

- Nonlinear least squares on ill-conditioned problems: log-space parametrisation, multi-start, convergence
  diagnostics, bootstrap intervals.
- Experimental design for a two-factor grid under a fixed compute budget; pre-registration of predictions.
- FLOP and parameter accounting, and the conventions that differ between papers.
- Learning-rate, warmup and batch-size scaling across model sizes (shared with axis 04).
- Building a single-epoch byte corpus of known size and a fixed validation split (shared with axis 01).
- Reading log-log plots critically: curvature, local slopes, and the range a line was fitted on.

## Compute and cost

All numbers are estimates. `cost_usd` is 0.0 because tier 0 is owned hardware; electricity is not counted.

**Throughput assumption.** The baseline run measured 435,356 tokens/s for 854,272 parameters on MPS
(`experiments/core-byte-gpt-smoke/results.json`). With $C = 6ND$ that is
$6 \times 854{,}272 \times 435{,}356 \approx 2.23\times10^{12}$ FLOP/s. The envelopes assume $2.2\times10^{12}$
FLOP/s for every model at least as large as the baseline. This is unmeasured above 0.85M parameters; larger
models may run faster or slower per FLOP, and the first grid cells must be timed before the rest is launched.
Models smaller than the baseline are assumed capped at the measured token rate instead.

**Model family** (vocabulary 256, context 256, MLP ratio 4, tied embeddings;
$N = n_{layer}(12d^2 + 4d) + 514d$, which gives 854,272 for the baseline):

| $d$ | layers | parameters |
|---|---|---|
| 48 | 2 | 80,352 |
| 80 | 3 | 272,480 |
| 128 | 4 | 854,272 |
| 192 | 6 | 2,757,504 |
| 256 | 8 | 6,431,232 |
| 384 | 10 | 17,907,456 |
| 512 | 12 | 38,036,480 |
| 768 | 12 | 85,366,272 |

**Grid** (`scale-isoflop-byte-grid`). Budgets $3\times10^{14}$, $10^{15}$, $3\times10^{15}$, $10^{16}$,
$3\times10^{16}$ FLOPs; a cell is kept if $D = C/(6N)$ lies between $10^{7}$ and $2\times10^{9}$ tokens, which
gives 4 + 4 + 6 + 6 + 5 = 25 cells.

- Grid: $4(3\times10^{14}) + 4(10^{15}) + 6(3\times10^{15}) + 6(10^{16}) + 5(3\times10^{16}) = 2.33\times10^{17}$
  FLOPs, $1.05\times10^{10}$ tokens.
- Two extra seeds on the two smallest budgets: $2 \times (1.2\times10^{15} + 4\times10^{15}) = 1.04\times10^{16}$
  FLOPs, $3.6\times10^{9}$ tokens.
- Learning-rate sweep, 3 rates × 3 sizes at $10^{15}$: $9\times10^{15}$ FLOPs, $8.4\times10^{8}$ tokens.
- Total $2.53\times10^{17}$ FLOPs, $1.49\times10^{10}$ tokens, 50 runs: $2.53\times10^{17} / 2.2\times10^{12}$ s
  = 31.9 h.
- Correction for the two sub-baseline sizes: their $6.1\times10^{9}$ tokens at 435,356 tokens/s take 3.9 h
  instead of the 1.0 h the FLOP rate predicts, so +2.9 h → 34.8 h. With 10% for evaluation: **38 h**.
- Largest single run: $2\times10^{9}$ tokens, so the corpus must hold at least 2 GB of unique bytes.
- Memory, 85M model, batch 64 × 256, fp32: weights, gradients and two Adam moments
  $= 16 \times 85.4\times10^{6}$ bytes = 1.4 GB; activations kept for the backward pass, roughly 0.9 GB per block
  (six tensors of width $d$ at 50 MB, two of width $4d$ at 201 MB, attention probabilities at 201 MB) × 12 blocks
  = 10.9 GB; total about **13 GB**. Halving the batch halves the activation term.

At a placeholder ratio of 20 tokens per parameter (the near-optimal multiplier reported for subword models
[@gadre2024language]; unknown for bytes), $N_{opt} = \sqrt{C/120}$ runs from 1.6M at $3\times10^{14}$ to 15.8M at
$3\times10^{16}$. The grid therefore brackets a plausible optimum only up to about 16M parameters; the 38M and
85M cells lie on the undertrained side and constrain the capacity term only.

**Other experiments.**

| id | Arithmetic | FLOPs | Wall |
|---|---|---|---|
| `scale-fit-procedure-replication` | curve fits and bootstrap on public tables, no training | — | 0.5 h |
| `scale-heldout-compute-extrapolation` | 2 runs at $10^{17}$: 17.9M × $9.3\times10^{8}$ tokens, 38.0M × $4.4\times10^{8}$ tokens | $2\times10^{17}$ | 25.3 h, +10% → 28 h |
| `scale-noise-shifts-optimal-ratio` | 6 cells at $3\times10^{15}$ + 6 at $10^{16}$, $5.7\times10^{9}$ tokens | $7.8\times10^{16}$ | 9.8 h, +10% → 11 h |
| `scale-metric-induced-emergence` | 7 sizes (0.08M–38M) × $10^{8}$ tokens: $6 \times 6.63\times10^{7} \times 10^{8}$ | $4.0\times10^{16}$ | 5.0 h, +10% → 5.5 h |
| `scale-testtime-vs-parameters` | 2 models × $10^{8}$ tokens ($2.4\times10^{16}$) + $1.6\times10^{7}$ sampled tokens | $2.4\times10^{16}$ | 3.1 h + 0.5 h sampling → 4 h |

Total for the axis: about 87 hours of tier 0, $0. The last experiment drops to 0.5 h if it reuses the models of
the previous one.

**Beyond tier 0.** One compute-optimal validation point costs $6ND$ with $D = 20N$:

- 100M parameters: $6 \times 10^{8} \times 2\times10^{9} = 1.2\times10^{18}$ FLOPs = 6.3 days at the tier-0 rate.
  Feasible once, on this machine.
- 1B parameters: $6 \times 10^{9} \times 2\times10^{10} = 1.2\times10^{20}$ FLOPs = 631 days at the tier-0 rate.
  Not a tier-0 experiment.
- Illustration only, with two assumptions that are **not sourced**: a rented GPU sustaining $10^{14}$ FLOP/s in
  the $6ND$ sense, at 2 USD per GPU-hour. Then the 1B point is $1.2\times10^{20} / 10^{14}$ s = 333 GPU-hours,
  about 670 USD. Both figures must be replaced by a measured throughput and a quoted price before any budget is
  committed; no such experiment is in the backlog.

Reproducing the published studies themselves is out of reach by construction: they rest on 400 or more runs up to
billions of parameters [@hoffmann2022training] [@muennighoff2023scaling]. The lab demonstrates the method and
measures local slopes; it does not re-derive frontier allocations.
