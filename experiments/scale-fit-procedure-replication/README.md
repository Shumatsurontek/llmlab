# scale-fit-procedure-replication

Backlog entry `scale-fit-procedure-replication` of `research/axes/05-scaling-laws/`. Nothing is trained.
The lab's own curve-fitting code is run on other people's data, to see whether it reproduces a known
fitting failure and its fix before it is trusted on the lab's scaling grid.

The law is $L(N, D) = E + A/N^{\alpha} + B/D^{\beta}$ [@hoffmann2022training]. The replication
[@besiroglu2024chinchilla] refitted it on points read back from Figure 4 of the original paper and
attributes the published estimate and its interval to an optimiser that stopped early, because the loss
was averaged over runs instead of summed. This experiment fits the same reconstructed points under three
procedures, each from the same 4,500 starts:

| procedure | Huber loss on log L | L-BFGS-B stopping | role |
|---|---|---|---|
| `mean_default` | averaged over runs | `scipy` defaults | what the replication attributes to the original |
| `sum_default` | summed | `scipy` defaults | the replication notebook's own grid fit; separates reduction from tolerance |
| `sum_converged` | summed | `ftol = 0`, `gtol = 1e-9` | the fix: summed and run to convergence |

and reports the compute-optimal exponent $a = \beta/(\alpha+\beta)$ with a bootstrap 80 % interval for
the first and the last.

## Data

`run.py` fetches `data/svg_extracted_data.csv` of the replication repository
(`epoch-research/analyzing-chinchilla`) at commit `9225883`, checksum-pinned in `config.toml`, into the
machine cache with the lab's `llmlab.data.text.fetch` (60 s timeout, 100 kB bound, failure on mismatch).
The repository has no licence file: the table is never written into this repository and `results.json`
holds no data point. 245 rows; tokens are `Training FLOP / (6 x Model Size)`; the five highest losses are
dropped, leaving 240.

The backlog's second check, the run table of Porian et al. [@porian2024resolving], is left out: at commit
`0dc60d9` its repository (`formll/resolving-scaling-law-discrepancies`) publishes results only as five
`.pickle.xz` files. Unpickling executes code, so they are not a data file this lab pins and reads.

## Where each setting comes from

Read in the replication paper (arXiv 2404.10102, ar5iv HTML) and in `data_analysis.ipynb` of its
repository at the pinned commit. The notebook was read, not executed.

| setting | value | source |
|---|---|---|
| objective | Huber of `LSE(a - alpha log N, b - beta log D, e) - log L`, summed over runs | paper, equation 2 |
| Huber delta | 1e-3 | paper, section 3 (after appendix D.2 of the original) |
| Huber form | `r^2 / 2` inside delta, `delta (abs(r) - delta / 2)` outside | notebook, `custom_huber_loss`; equal to `scipy.special.huber` |
| starts | alpha, beta in {0, 0.5, ..., 2}; e in {-1, -0.5, ..., 1}; a, b in {0, 5, ..., 25}: 4,500 | paper, section 3 |
| tokens | FLOP / (6 N) | notebook, cell 3 |
| dropped points | the five highest losses, 240 kept | paper, section 2 and table 1; notebook, cell 15 |
| best start | lowest loss among fits `scipy` reports successful | notebook, cell 18 |
| attributed procedure | loss averaged, L-BFGS-B at its defaults, also during the bootstrap | paper, sections 3.1 and 3.2; notebook, cells 74 and 75 |
| resamples | 4,000, 240 draws with replacement each | paper, section 3 |
| exponent | a = beta / (alpha + beta) | paper, equation 5 |

Mine, because the sources do not fix them or because I chose otherwise:

- **Gradient.** Written by hand and checked against central differences. The notebook lets L-BFGS-B
  difference the loss numerically and gives autograd gradients to BFGS; what the original did is not stated.
- **"Run to convergence".** L-BFGS-B with `ftol = 0`, `gtol = 1e-9`, at most 20,000 iterations; a fit is
  accepted when the gradient of the summed loss is at most 1e-6 in max-norm, whatever the line search
  reported. The replication used BFGS at `scipy` defaults instead (footnote 1); BFGS is run here from the
  selected point as a cross-check only.
- **Bootstrap start.** Each resample is fitted once, started at the procedure's own full-data estimate.
  The paper says the original's bootstrap fits moved little "from their initialization" without saying
  what it was; the replication starts its own at the original's published parameters.
- **Resampling.** `numpy.random.default_rng(1)`; the replication used the legacy generator, seed 42. The
  interval is the 10th to 90th percentile of all resamples (notebook, cell 59); the paper's text quotes a
  normal approximation, 2 x 1.28 x 0.018, about 0.05.

Two published numbers are not what this run computes. The replication's 0.5126 and its table 1 come from
equation 8, the same loss with a free scale fitted by BFGS, not from equation 2. Hoffmann et al.'s 0.454
was fitted on more than 400 runs, of which Figure 4 shows 245: no procedure here can be expected to
return 0.454 itself.

## Hypothesis

Written on 2026-12-20, before any fit on the reconstructed points. What I had seen by then: the table's
header, row count and checksum; the published numbers above; and a development run on synthetic noisy
points of my own (E = 2, A = 400, B = 1500, alpha = 0.35, beta = 0.30, 240 random points, 0.5 %
noise, every 20th start, 200 resamples). On those synthetic points `mean_default` moved $a$ by 0.045 and
its interval was 190 times narrower than `sum_converged`'s, and `sum_default` equalled `sum_converged`
to five decimals. H3, H4 and H5 are therefore informed by a synthetic rehearsal of the same mechanism.

After the hypotheses and `report.py` were written, and before the recorded run, `run.py` was dry-run on
the real table with every second value of each grid axis (243 starts) and 100 resamples. That dry run
already showed an answer to all five: $a$ = 0.5139 with an interval 0.051 wide under `sum_converged`,
0.4495 with an interval 0.0013 wide under `mean_default` (ratio 39, below the 50 I expected), and
`sum_default` equal to `sum_converged` to four decimals. The recorded run differs by the full 4,500
starts and 4,000 resamples; nothing in the code, the thresholds or the settings was changed after the
dry run except lint fixes (line lengths, one unused name) and number formatting in `report.py`.

- **H1.** `sum_converged` gives $a$ in [0.505, 0.520]. Expected 0.513: the replication publishes 0.5126,
  and its notebook's summed grid fit prints alpha 0.3473, beta 0.3672, hence 0.5139.
- **H2.** The bootstrap 80 % interval of $a$ under `sum_converged` is between 0.040 and 0.065 wide.
  Expected 0.051, the notebook's percentile width; the paper says about 0.05, from a standard error
  of 0.018.
- **H3 (backlog).** `mean_default` and `sum_converged` differ in $a$ by at least 0.03. Expected to hold,
  direction not predicted. Published gap: 0.513 against 0.454, on different points. The two fits use the
  same 240 points, so the threshold is resolvable down to the spread of $a$ among the starts that reach
  the best loss, expected below 1e-4.
- **H4 (backlog).** The 80 % interval under `sum_converged` is at least 10 times wider than under
  `mean_default`. Expected a ratio above 50, the published one (about 0.05 against 0.454 to 0.455).
- **H5.** `sum_default` is within 0.005 of `sum_converged` in $a$: at this loss scale, summing alone
  repairs the point estimate. Expected within 0.002.

## Envelope

| quantity | bound |
|---|---|
| data | one 23 kB table, 100 kB bound, 60 s timeout, sha256 pinned |
| starts | 4,500 per procedure, three procedures; hard bound 5,000 |
| optimiser | 15,000 iterations per fit at defaults, 20,000 for `sum_converged`; a start that hits the bound is counted, not selected |
| bootstrap | 4,000 resamples for two procedures, hard bound 4,000, seed 1; more than 1 % unaccepted fits raises |
| wall clock | 600 s, enforced; about 140 s expected (synthetic timings: 2, 4 and 19 ms per start, 0.5 and 5 ms per resample) |
| tier | 0, CPU only, cost 0 USD |

## Result

Run once on 2026-12-20: 76 s, `scipy` 1.18.1, 240 of 245 points, 4,500 starts per procedure, 4,000
resamples, seed 1. All eight self-checks passed first, including the summed loss at the optimum the
replication notebook prints (within 1e-8 of its printed 0.0010182740).

| procedure | E | A | B | alpha | beta | a | summed Huber | 80 % interval of a | width |
|---|---|---|---|---|---|---|---|---|---|
| `mean_default` | 1.7784 | 811.33 | 661.15 | 0.3785 | 0.3090 | 0.4495 | 0.0011093833 | 0.4488 to 0.4501 | 0.00136 |
| `sum_default` | 1.8172 | 477.82 | 2143.44 | 0.3473 | 0.3672 | 0.5139 | 0.0010182740 | not computed | |
| `sum_converged` | 1.8172 | 477.83 | 2143.42 | 0.3473 | 0.3672 | 0.5139 | 0.0010182740 | 0.4921 to 0.5409 | 0.0488 |
| published, replication | 1.8172 | 482.01 | 2085.43 | 0.3478 | 0.3658 | 0.5126 | 0.0010228428 here | standard error 0.018 | about 0.05 |
| published, original | 1.6934 | 406.4 | 410.7 | 0.3392 | 0.2849 | 0.454 | 0.0012353058 here | 0.454 to 0.455 | 0.001 |

- **H1 held.** `sum_converged` gives $a$ = 0.5139, inside [0.505, 0.520] and 0.0013 above the published
  0.5126. It is the notebook's own summed grid fit to four decimals (alpha 0.3473, beta 0.3672,
  E 1.8172).
- **H2 held.** The 80 % interval is 0.0488 wide (expected 0.051, published about 0.05); the two halves
  of the resamples give 0.0493 and 0.0486. Standard deviation of $a$ 0.0194, against 0.018 in the
  paper's text and 0.02 in its table 1. The interval excludes 0.454.
- **H3 held.** `mean_default` gives $a$ = 0.4495, 0.0644 below `sum_converged`, twice the threshold.
  Starts that reach the best summed loss agree on $a$ to 3.3e-8, so the shift is not optimiser noise.
- **H4 held, below my expectation.** The interval under `mean_default` is 0.00136 wide, 35.8 times
  narrower than under `sum_converged`; I expected more than 50. The threshold was 10.
- **H5 held.** `sum_default` equals `sum_converged` to five decimals in $a$.

What the diagnostics say about the mechanism:

- Under `mean_default` every one of the 4,500 fits ends with `scipy` reporting convergence, after a
  median of 4 iterations (78 under `sum_converged`). The selected fit has a summed loss 8.95 % above the
  optimum and a gradient of 2.7e-2; continued with the converged stopping rule it reaches the same
  optimum, $a$ = 0.5139, in 81 iterations. The optimiser reported success on a point that was not a
  minimum.
- Its bootstrap fits take a median of 2 iterations and move $a$ by a median of 0.00003 from the start;
  under `sum_converged` they take 63 and move it by 0.0136. The narrow interval measures how little the
  optimiser moved, as the replication says.
- Summing is enough here for the point estimate (H5), but not for agreement between starts: the starts
  within 1e-6 of the best loss spread over 3.3e-4 in $a$ under `sum_default` (354 starts) and over
  3.3e-8 under `sum_converged` (2,061 starts).
- `sum_converged`: 4,498 of 4,500 fits pass the gradient criterion, yet `scipy` labels 716 of them
  "abnormal" because the line search runs out of precision once `ftol` is 0. The optimiser's success
  flag is wrong in both directions: true on the early stops above, false on converged fits here.
- The BFGS cross-check took no step from the selected point (gradient 1.6e-9): it found nothing to
  improve, which is weaker than an independent optimiser arriving there. The agreement of 2,061 starts
  is the evidence of convergence.

Three observations I did not predict:

- `mean_default` lands at 0.4495 with an interval 0.0014 wide, close to the original's 0.454 and 0.001.
  It is one start out of 4,500, the only one within 1e-6 of the best averaged loss, and on other points
  than the original's: the run does not show that the closeness is more than luck.
- The original's own published parameters give beta / (alpha + beta) = 0.2849 / 0.6241 = 0.4565,
  outside its published interval 0.454 to 0.455. Their summed loss on these points is 21 % above the
  optimum.
- The five dropped points are exactly the five lowest tokens-per-parameter ratios, the largest being
  0.404; the paper says below 0.4.

Reading: the lab's fitter reproduces both the failure and the fix on the reconstructed points. For the
lab's own scaling grid: sum the loss, stop on the gradient and not on `scipy`'s success flag, check
that many starts agree, and never read an interval from bootstrap fits without their iteration counts.

## Does not show

- Anything about this lab's models, or anything new about the original ones: no model is trained, and
  the points are a digitised subset (245 of more than 400) whose losses carry about 0.01 of colour-scale
  error.
- What the original authors' code did. `mean_default` is the replication's description of it, run with
  this lab's gradient and bootstrap start on different points.
- Whether an early-stopped fit typically lands near 0.45: only the selected start of each procedure
  was recorded, not the spread of $a$ over the 4,500 `mean_default` fits.
- That the fitter is right on a table with another noise structure. The self-checks cover closed forms,
  noiseless recovery and one printed value of the reference notebook.
- The second data set of the backlog entry (Porian et al.), left out for the reason given under Data.
- Sensitivity to the choices listed as mine, to the Huber delta, or to keeping the five dropped points.
  One bootstrap seed; the two halves of the resamples are reported as the only Monte Carlo check.

## Verification

```
$ uv run llmlab run experiments/scale-fit-procedure-replication
$ uv run python experiments/scale-fit-procedure-replication/report.py
```

`report.py` prints one line per hypothesis, then the fitted parameters, the grid and bootstrap
diagnostics of each procedure and the BFGS cross-check.
