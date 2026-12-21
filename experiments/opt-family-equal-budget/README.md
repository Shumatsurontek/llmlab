# opt-family-equal-budget

Backlog entry `opt-family-equal-budget` of `research/axes/04-optimizers/`: do optimizer families end at the
same loss when each gets the same tuning budget? The comparison template is the equal-sweep benchmark of
[@zhao2024deconstructing]; the reference point is the lab's tuned AdamW (learning rate 6e-3, weight decay
0.3; 3-seed means 1.5507 and 1.5577 nats in `opt-adamw-weak-baseline` and `opt-adamw-grid-extension`).

**What was cut from the backlog entry, and why.** The entry asks for 7 optimizers x 16 trials plus 2 extra
seeds, 126 runs and 1.5 hours. The budget here is 30 minutes of training, at most 50 runs. This experiment
is 5 optimizers x 6 trials plus 2 extra seeds, 40 runs.

- **7 optimizers to 5.** RMSProp and Adam with L2 are dropped. Both are diagonal adaptive rules, the family
  AdamW already stands for, so the five arms left still hold one rule per family of the survey's table: no
  adaptivity (SGD), diagonal adaptive (AdamW), reduced state (Adafactor, Lion), orthogonalised (Muon). Adam
  with an L2 coefficient of 0 is AdamW with decay 0, recorded at 6 learning rates in
  `opt-adamw-weak-baseline`; a non-zero coefficient would be a second tuned dimension.
- **16 trials to 6**, over the learning rate only. Every other hyperparameter is fixed at its source's
  default or by a stated rule (table below).
- **Metrics.** The pre-clip gradient norm is dropped: the core loop does not expose it and an experiment
  does not change the core. Kept: best-of-6 loss with 3 seeds on the best trial, the loss against
  learning rate curve, diverged runs, optimizer state bytes, throughput.

**Arms.**

| arm | rule | learning rates (factor 2 apart) | where the grid sits | weight decay | fixed |
|---|---|---|---|---|---|
| `sgd-nesterov` | `torch.optim.SGD`, Nesterov | 0.05 to 1.6 | a guess; the survey has no sourced value | 0 | momentum 0.9 |
| `adamw` | the lab's `build_optimizer` | 7.5e-4 to 2.4e-2 | 6e-3, the recorded baseline, is the 4th point | 0.3 | betas 0.9, 0.95; eps 1e-8 |
| `adafactor` | `torch.optim.Adafactor` | 0.01 to 0.32 | from the documented default 0.01 to 0.3, which is AdamW's step 6e-3 over the initial weight scale 0.02 | 0 | decay exponent -0.8, clip 1.0, floor 1e-3, no momentum |
| `lion` | `optimizers.py` | 1.25e-4 to 4e-3 | AdamW's grid divided by 6 | 1.8 | betas 0.9, 0.99 |
| `muon-adamw` | `optimizers.py` | 7.5e-4 to 2.4e-2 | AdamW's grid | 0.3 | momentum 0.95, 5 Newton-Schulz steps; AdamW part as the baseline |

Decay applies to tensors of two or more dimensions only, as in the baseline. Choices that are mine:

- **Lion** [@chen2023symbolic]: the authors put a suitable learning rate 3 to 10 times below AdamW's and the
  decay 3 to 10 times above (section 5). I take 6 for both, so the product of learning rate and decay at
  each grid position equals AdamW's. The survey reports the same factor in [@wen2025fantastic].
- **Muon** [@liu2025muon] [@muon]: the variant with decoupled decay and the `0.2 * sqrt(max(A, B))` step
  factor (equation 4), on the 16 attention and feed-forward matrices; AdamW with the baseline settings on
  the embeddings, the tied head, gains and biases. The paper states that this factor lets Muon reuse AdamW's
  learning rate and weight decay (section 2.2), so one learning rate drives both rules and the grid is
  AdamW's. The factor is applied inside the optimizer's step; no parameter group has its own rate.
- **Adafactor** [@shazeer2018adafactor], as shipped in PyTorch 2.11.0: the trial value is not a step size
  but the cap of the relative step, `rho_t = min(lr_t, 1 / sqrt(t))`, multiplied by the weight scale of each
  tensor. Where the lab's schedule exceeds `1 / sqrt(t)` the optimizer's own rule wins: on 0, 0, 0, 407, 710
  and 954 of the 1,000 steps for the six trials. The top of this grid is therefore close to saturated.
- **SGD**: decay 0. Under SGD the shrink per step is learning rate x decay; at these rates AdamW's 0.3
  would remove 1.5 % to 48 % of every weight per step, and scaling the decay per trial would tune a second
  quantity. AdamW's own decay moves its loss by at most 0.029 nats (`opt-adamw-weak-baseline`), below H2's
  threshold.

**Why the tuning budget is equal, and where it is not.** Equal, and enforced by `run.py`, which refuses any
other configuration: the same number of trials (6), the same seed for them, grids of the same logarithmic
spacing and width (factor 2, 32x end to end), one tuned quantity, the same 2 confirmation seeds on the best
trial, the same model, data, schedule, clipping and token budget.

Not equal: where each grid sits. AdamW's is centred on an optimum found with 90 earlier runs that also
tuned its weight decay. Muon and Lion inherit that position through their papers' rules. Adafactor's and
SGD's positions are weaker priors, SGD's an unsourced guess. A grid that misses is visible: the report
flags an arm whose best trial is on the edge of its grid.

**Reading rules, fixed before the run.**

- The best trial of an arm is its finite trial of lowest validation loss on seed 1; the lower rate wins an
  exact tie. Seeds 2 and 3 are run at that rate. The 3-seed mean includes the selecting seed.
- An arm whose best trial is on the edge of its grid has an unbracketed optimum: its mean is an upper bound
  on its tuned loss, and every verdict that uses it says so.
- A run whose training loss or final validation loss is not finite is recorded as `diverged`, not dropped.
  An arm with fewer than 3 finite seeds at its best rate leaves the hypotheses that use it undecided.

## Hypothesis

Written before any run, on 2026-12-20. Losses are final validation losses in nats per byte, means of 3 seeds
on each arm's best trial. 0.023 nats is the smallest difference of 3-seed means the lab can read
(`core-repeat-spread-tuned`).

1. **H1 (backlog: the adaptive arms agree).** The largest minus the smallest mean of AdamW, Adafactor and
   Lion is at most 0.023 nats. The backlog says 0.02, which is below what can be read. Prediction: **fails**,
   spread between 0.03 and 0.20. AdamW between 1.54 and 1.57; Lion between 0.01 below and 0.04 above AdamW;
   Adafactor between 0.03 and 0.20 above it, having no momentum and a step tied to weights that start small.
2. **H2 (backlog: SGD is apart).** SGD with Nesterov momentum ends at least 0.10 nats above AdamW.
   Prediction: **holds**, by 0.4 to 1.0 nats (SGD between 1.95 and 2.55).
3. **H3 (the orthogonalised update is ahead).** Muon with AdamW ends more than 0.023 nats below AdamW.
   Prediction: **holds narrowly**, between 0.01 and 0.07 below, 0.04 expected. The survey's independent
   figure for matrix-based optimizers is about 1.3x fewer tokens under 520M parameters
   [@wen2025fantastic]; that such a factor is worth about 0.04 nats at this budget is my guess, not a
   sourced number.
4. **H4 (cost).** Steady throughput is at least 0.80 of AdamW's for Muon with AdamW and at least 0.60 for
   Adafactor. Prediction: 0.86 and 0.68, from the step costs of the survey's local probe (1.16x and 1.46x
   with the PyTorch built-ins). The local Muon iterates in 32-bit floats, the built-in in bfloat16.

Checks, not hypotheses:

- AdamW at 6e-3 and seed 1 lands within 0.012 nats of the 1.5520 recorded by `opt-adamw-weak-baseline`
  (0.012 is the widest spread of equal-seed repeats in `core-repeat-spread-tuned`).
- Optimizer state bytes equal the counts derived from the tensor shapes: 3,417,088 for SGD and Lion (one
  tensor per parameter), 6,834,320 for AdamW, 3,688,448 for Muon with AdamW, 45,200 for Adafactor.

## Envelope

| quantity | bound |
|---|---|
| runs | 5 arms x (6 trials + 2 confirmation seeds) = 40; `run.py` refuses more than 50 |
| per run | 854,272 parameters, 1,000 steps x 64 x 256 = 16,384,000 bytes, warmup 100 steps, cosine to 10 % |
| bytes | 40 x 16,384,000 = 655,360,000 |
| expected time | 24 x 34.3 s (SGD, AdamW, Lion) + 8 x 34.3 x 1.16 (Muon) + 8 x 34.3 x 1.46 (Adafactor) = 1,542 s, 25.7 min |
| wall clock | 180 s per run and 4,000 s for the script (40 runs x 100 s), both enforced. First sized at 2,080 s (40 x 40 s x 1.3); raised before the first run because `opt-warmup-beta2-schedule`, sized the same way, exceeded its bound while other jobs loaded the machine |
| tier | 0, cost 0 USD |

34.3 s per run is measured (`opt-adamw-grid-extension`). The factors 1.16 and 1.46 are the survey's
informal probe of the built-ins, not recorded results; the cost of the local Lion and Muon on this
accelerator is not measured. If the script exceeds its bound, no result is written.

## Result

Run on 2026-12-20: 40 runs, none diverged, none above the unigram baseline; 12 self-checks passed.

| arm | best learning rate | loss per seed (nats) | mean | seed stdev | trials within 0.05 of the best | bytes/s |
|---|---|---|---|---|---|---|
| SGD, Nesterov | 0.4 | 2.1141, 2.0988, 2.1156 | 2.1095 | 0.0093 | 2 of 6 | 486,817 |
| AdamW | 0.006 | 1.5535, 1.5336, 1.5648 | 1.5506 | 0.0158 | 3 of 6 | 463,050 |
| Adafactor | 0.16 | 1.8399, 1.8448, 1.8266 | 1.8371 | 0.0094 | 3 of 6 | 330,449 |
| Lion | 0.004, edge of the grid | 1.6519, 1.6230, 1.6580 | 1.6443 | 0.0187 | 1 of 6 | 479,069 |
| Muon with AdamW | 0.006 | 1.5122, 1.5158, 1.5233 | 1.5171 | 0.0057 | 4 of 6 | 421,401 |

- **H1 failed, as predicted, and more widely than predicted.** The spread of AdamW, Adafactor and Lion is
  0.2865 nats against a bound of 0.023. Adafactor is 0.2865 above AdamW (predicted 0.03 to 0.20). Lion is
  0.0936 above AdamW (predicted between 0.01 below and 0.04 above), but its best trial is the largest
  learning rate of its grid and the loss was still falling by 0.077 per doubling: Lion's number is an upper
  bound on its tuned loss, and its distance to AdamW is not measured.
- **H2 held.** SGD with Nesterov momentum ends 0.5589 nats above AdamW (predicted 0.4 to 1.0).
- **H3 held, narrowly.** Muon with AdamW ends 0.0335 nats below AdamW (threshold 0.023; predicted 0.04).
  The margin over the threshold is 0.010 nats, less than the 0.0158 stdev of AdamW's three seeds. It is
  also the arm least sensitive to its learning rate: 4 of 6 trials within 0.05 nats of its best. Grid resolution alone can cost an arm about 0.03
  nats (see below), as much as the whole gap: read H3 as "not behind AdamW", not as a measured lead.
- **H4 held.** Throughput against AdamW: 0.910 for Muon with AdamW (predicted 0.86), 0.714 for Adafactor
  (predicted 0.68).
- **Checks held.** AdamW at 6e-3 and seed 1 is 0.0015 nats from the recorded 1.5520; its 3-seed mean, 1.5506,
  sits next to the two recorded means of the tuned baseline (1.5507 and 1.5577). Optimizer state bytes equal
  the counts derived from the shapes for all five arms.

Each arm had the same tuning budget, 6 learning rates on one seed, on a grid chosen before the run. The
budget is equal; whether the grids were equally well placed is not: Lion's was not.

## Does not show

- Any ranking at frontier scale: 0.85M parameters, 16.4M bytes (about 16 passes over a 1 MB corpus), and a
  byte vocabulary with no large embedding matrix, where adaptivity is reported to matter most.
- A tuned optimum per arm. Six trials a factor 2 apart leave the best grid point up to a factor 1.41 from
  the optimum; for AdamW the recorded loss moves by 0.059 nats between 3e-3 and 6e-3, so grid resolution
  alone can cost an arm up to about 0.03 nats, more than H1's threshold. Decay, betas, momentum, warmup and
  clipping are not tuned for any arm, and AdamW's decay was tuned earlier while the others' was set by rule.
- Sensitivity beyond a sketch: the curves are single-seed, and neighbouring trials closer than about 0.02
  nats cannot be ordered.
- An unbiased loss: the best trial is selected on the validation windows that report it, and the selecting
  seed is in the mean. The bias is the same for every arm.
- Plain SGD: the loop clips the global gradient norm at 1.0 for every arm, which bounds SGD's step.
- Adafactor as published: this is PyTorch's variant, and its two largest trials mostly follow the
  optimizer's own `1 / sqrt(t)` rule instead of the lab's schedule.
- Muon in general: one variant, 5 iterations in 32-bit floats. The update's singular values are within 0.32
  of 1 only where the normalised input's exceed 0.005, which the square attention projection need not meet.
- Optimizer speed in general: Python-level update rules on one machine, in a loop that synchronises the
  device at every step.
- A token speed-up: losses are read once, at the end of one schedule length.

## Verification

```
$ uv run llmlab run experiments/opt-family-equal-budget
$ uv run python experiments/opt-family-equal-budget/report.py
```

`report.py` prints the loss against learning rate table of each arm, its best trial with the 3-seed mean
and standard deviation, and one line per hypothesis and check with the measured number and its threshold.

Before any training, `run.py` executes the 12 checks of `optimizers.py` on CPU and records their names
under `self_checks`; a failed check stops the script. They cover: two Lion steps computed by hand, and
Lion's update of exactly one learning rate per coordinate; the Newton-Schulz iteration against the scalar
polynomial applied to the singular values of an SVD, against a scaled orthogonal matrix in closed form,
and against `U V^T` on matrices of the model's shapes; one Muon step against equation 4 built from an SVD;
five Muon steps against `torch.optim.Muon` (within 2 % of the distance travelled, the reference iterating
in bfloat16); the local AdamW rule against `torch.optim.AdamW` over five steps; the built-in SGD and
Adafactor rules against values computed by hand; and the split of the model's parameters between rules.

Update rules were read in their sources, with equation numbers in the docstring of `optimizers.py`.
