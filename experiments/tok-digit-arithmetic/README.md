# tok-digit-arithmetic

Backlog entry `tok-digit-arithmetic` of `research/axes/02-tokenizers/`. GPT-3.5 adds 7- to 9-digit numbers
better when commas force its 3-digit number tokens to be grouped from the right than with its default
grouping from the left; the paper measures this at inference on pretrained models [@singh2024tokenization].
The survey's open question is whether the direction matters for a model trained with one scheme from the
start. This experiment trains the lab's smallest GPT (width 128, 4 layers) from scratch on addition with
three number tokenisations and scores greedy exact match on held-out sums.

## Design

One example is `A + B = S <end>`. Every number is written most significant token first, the sum included,
in every arm; the sum is never reversed. The arms differ only in how digits are grouped into tokens:

| arm | grouping | `1000007 + 12345678 = 13345685` |
|---|---|---|
| `digit` | one token per digit | `1 0 0 0 0 0 7 + 1 2 3 4 5 6 7 8 = 1 3 3 4 5 6 8 5` |
| `l2r3` | threes from the left, remainder last | `100 000 7 + 123 456 78 = 133 456 85` |
| `r2l3` | threes from the right, remainder first | `1 000 007 + 12 345 678 = 13 345 685` |

- **Tokens** (`numtok.py`). A number token is a digit string of 1 to 3 digits, leading zeros included: `7`,
  `07` and `007` are three tokens. With `+`, `=`, `<end>` and padding the vocabulary is 14 for `digit` and
  1,114 for both 3-digit arms. Unlike the paper, no separator token marks the groups: its commas are tokens
  of their own, which would lengthen one arm only.
- **Model.** Core `GPT`, width 128, 4 layers, context 32, tied output head. Parameters outside the token
  embedding are 792,832 in every arm, asserted against the closed form
  `32·128 + 4·(12·128² + 4·128) + 2·128`. The token embedding is 1,792 parameters for `digit` and 142,592
  for the 3-digit arms: totals 794,624 and 935,424. The 3-digit arms use 13 of the 32 positions.
- **Data** (`addition.py`). Each operand length is drawn uniformly from 7, 8, 9, then the operand uniformly
  among integers of that length. Training problems are drawn on the fly from the run's seed, so the three
  arms of one seed see the same problems in the same order. The test set is 2,000 distinct problems for
  each of the 9 ordered pairs of operand lengths, 18,000 in all, fixed by `test_seed`. A training draw that
  hits a test pair is redrawn, and every batch is asserted free of test pairs.
- **Training** (`loop.py`). The core loop samples windows from one token stream and takes loss on every
  position. Here one row is one problem and loss is taken on the sum and `<end>` only, the usual way this
  task is trained, so the loop is local: 52 lines, with the core's schedule and AdamW, a step bound, a
  wall-clock bound and a divergence check. A diverged seed is recorded, not fatal.
- **Scores** (`scoring.py`). Exact match: greedy decoding with `llmlab.sample.generate` (`top_k = 1`), the
  tokens before `<end>` detokenised to an integer and compared with `a + b`; a continuation without `<end>`
  or with a symbol in the sum counts as wrong. Answer nats: minus the log-probability of the correct sum
  and `<end>`, per problem; it is the probability of one string whatever the grouping, so it compares
  across arms. Both are reported for all problems, per operand-length pair, and split two ways: `aligned`
  (both operands and the sum have the same number of digits, the only case where `l2r3` tokens of the three
  numbers have equal place value) and the paper's `length_match` (the sum has the length of at least one
  operand, Section 4.1).

## CPU pilot

A pilot is not the experiment: one seed, CPU, 200 test problems per pair instead of 2,000. It was run to
size the budget, on 2026-12-20, with the model and optimiser setting of `config.toml`.

| arm | steps x batch | exact match | answer nats | digit share |
|---|---|---|---|---|
| `r2l3` | 1,500 x 512 | 0.6 % | 7.70 | 0.64 |
| `l2r3` | 1,500 x 512 | 0.0 % | 16.05 | 0.27 |
| `digit` | 1,500 x 512 | 0.0 % | 13.60 | 0.39 |
| `r2l3` | 4,000 x 512 | 4.2 % | not recorded (1.13 per answer token) | 0.75 |

Exact match is pinned at the floor at the budget this experiment is allowed, and reaches only 4.2 % at 2.7
times that budget. Two other optimiser settings for `r2l3` over 1,200 steps (learning rate 3e-3; weight
decay 0.03) ended at 2.10 and 2.02 nats per answer token, against 1.89 for the configured setting over
1,500 steps: nothing tried moves the arm off the floor. The 12-minute limit on accelerator time fixes the
budget; the pilot does not say how many steps would lift exact match off the floor, only that 4,000 are
not enough.

## Hypothesis

Written before the run, on 2026-12-20, after the pilot above. Each number is the mean of 3 seeds on the
18,000 test problems.

- **H1 (backlog).** `r2l3` exact match is at least 10 points above `l2r3`. Prediction: `r2l3` between 0.2 %
  and 3 %, `l2r3` below 0.1 %, so the gap is below 3 points and H1 is **not decided**.
- **H2 (backlog).** `digit` exact match is within 5 points of `r2l3`. Prediction: `digit` below 0.1 %; not
  decided, for the same reason.
- **H3 (H1 restated on a metric the budget can resolve).** `l2r3` answer nats exceed `r2l3` answer nats by
  at least 2.0, and every `r2l3` seed is below every `l2r3` seed. Prediction: a gap between 6 and 10 nats
  (`r2l3` 7 to 9, `l2r3` 15 to 17).
- **H4 (H2 restated).** `digit` answer nats are within 1.0 of `r2l3`. Prediction: fails, `digit` is 4 to 8
  nats above `r2l3`.

Reading rule, fixed now. If both arms of H1 or H2 are below 10 % exact match, or both above 90 %, that
hypothesis is not decided: below 10 % a 10-point gap cannot appear and a 5-point agreement is automatic,
above 90 % the same holds from the other side. So if every arm is at 0 %, H1 and H2 say nothing about
tokenisation and H3 and H4 carry the comparison. If every arm is at 100 %, H1 and H2 say nothing either,
and H3 and H4 are not decided: answer nats would then compare confidence in answers that are already
right, and the budget would have to be cut in a new experiment. A diverged seed leaves all four not
decided.

The split by `aligned` and `length_match` carries no hypothesis. In the pilot `l2r3` was 1.0 nat better on
aligned problems than on the others (15.2 against 16.2) and `r2l3` 0.8 (7.0 against 7.8): the same
difference in both arms. At this budget `l2r3` has not learned the aligned case either, so the paper's
pattern of errors has nothing to show up in.

## Envelope

| quantity | bound |
|---|---|
| runs | 3 arms x 3 seeds (1, 2, 3), 1,500 steps x 512 problems = 768,000 problems each |
| input positions | `digit` 23,040,000 per run (30 per row), 3-digit arms 9,216,000 (12 per row); 124,416,000 in all |
| parameters | 794,624 (`digit`), 935,424 (`l2r3`, `r2l3`); 792,832 outside the token embedding in all three |
| scoring | 18,000 test problems per run; 900 of them at steps 300, 600, 900, 1,200, 1,500 |
| wall clock | 150 s per training run and 1,500 s for the script, both enforced; 320 to 500 s expected |
| tier | 0, cost 0 USD |

Throughput at this shape has not been measured. The estimate starts from the ladder's 491,408 tokens/s
for the same model body at batch 64 x context 256: 16,384 positions and 33.3 ms per step. A `digit` step is
512 x 30 = 15,360 positions, 6 % fewer, with attention over 30 positions instead of 256 and a 14-wide head,
so it should take at most 33.3 ms: at least 15,000 problems per second. A 3-digit step is 6,144 positions
through a 1,114-wide head, 0.43 times the multiply-adds of the measured step; the ladder reads the 0.85M
model as slowed 3.6 times by per-step overhead, which does not shrink with the row, so the estimate is
between 14 and 33 ms: 15,000 to 36,000 problems per second. Building a batch on the host measured 1.2 ms.
Training is therefore at most `9 x 1,500 x 34.5 ms = 466 s`, and 290 s if the 3-digit arms run at 14 ms
per step; scoring is estimated at 25 s, not measured, and the self-checks took 4.4 s on CPU. The bounds were
first sized at 12 minutes for the script and 70 s per run, 1.45 and 1.3 times the upper estimates. They were
doubled before the first run: nothing here was timed on MPS, and two experiments with margins of that size
were stopped by their bound the same day while other jobs loaded the machine.

The backlog sized this entry at 964,864 parameters and 294,912,000 positions, for context 256 and a
vocabulary of 1,120.

## Result

Run on 2026-12-20: 9 runs in 284 s, none diverged, no malformed answer; 13 self-checks passed.

| arm | exact match per seed (%) | answer nats per seed | mean answer nats | sequences/s |
|---|---|---|---|---|
| `digit` | 0.00, 0.00, 0.01 | 14.387, 15.061, 14.854 | 14.767 | 23,556 |
| `l2r3` | 0.00, 0.00, 0.00 | 16.161, 16.007, 16.143 | 16.104 | 30,489 |
| `r2l3` | 0.55, 0.72, 0.00 | 7.516, 7.671, 15.813 | 10.334 | 30,465 |

- **H1 not decided, as predicted.** `r2l3` - `l2r3` exact match is +0.42 points; both arms are below 10 %.
- **H2 not decided, as predicted.** `digit` - `r2l3` is -0.42 points; both arms are below 10 %.
- **H3 held by its letter; read it as two seeds out of three.** `l2r3` - `r2l3` answer nats = +5.770
  (threshold 2.0; predicted 6 to 10), and every `r2l3` seed is below every `l2r3` seed. But seed 3 of
  `r2l3` ends at 15.813, 0.19 below the best `l2r3` seed and 8 nats above the other two `r2l3` seeds: its
  loss fell at the pace of `l2r3` for all 1,500 steps. Two seeds of the right-to-left grouping started to
  learn the answer and one did not; the mean of 10.334 describes neither.
- **H4 failed, as predicted.** `digit` - `r2l3` = +4.434 nats (threshold 1.0; predicted 4 to 8).

The backlog's hypotheses are about exact match, and at this budget no arm exceeds 0.72 %: this run says
nothing about them. What it shows is an early difference in learning speed on the answer's likelihood, in
the direction the paper reports, on two seeds of three.

## Does not show

- Whether grouping direction changes exact-match accuracy: the budget is expected to leave every arm
  near 0 %. H3 and H4 compare how far each arm has got in learning, not what it can finally do.
- Anything about a pretrained model adding in context: the published effect was measured at inference on
  GPT-3.5 and GPT-4 and changes with model version [@singh2024tokenization].
- The paper's own setting: its right-to-left arm has separator tokens, its problems are few-shot prompts,
  and its length-controlled set keeps sums at 9 digits or fewer, where here 9-digit operands also give
  10-digit sums.
- Equal compute: arms get equal steps and equal problems, so the 3-digit arms process 2.5 times fewer
  token positions than `digit`. An equal-token comparison would favour them further.
- Other answer formats or position schemes. The sum is written most significant token first with learned
  absolute positions; a reversed sum or a scratchpad is a different intervention and is not tried.
- One optimiser setting, tuned on Shakespeare bytes, for all arms; no per-arm tuning.
- 3 seeds: the seed spread of answer nats on this task is not known before this run.

## Verification

```
$ uv run llmlab run experiments/tok-digit-arithmetic
$ uv run python experiments/tok-digit-arithmetic/report.py
```

`run.py` executes the 13 checks of `selfcheck.py` on CPU before training and lists them under
`self_checks`: chunk boundaries and token ids against hand cases for 7-, 8-, 9- and 10-digit numbers;
round trips on integers with zero runs inside chunks; the vectorised encoder, the row layout and the loss
mask against the string definition; operand lengths; a small problem space where held-out pairs must be
redrawn and never reach training; the test set fixed by its seed; answer nats of a uniform model equal to
tokens times ln(vocabulary); the parameter closed form; loss at initialisation within 0.1 nats of
ln(vocabulary) for each arm; one batch overfit below 0.05 nats and decoded exactly.

`report.py` prints the four hypotheses against their thresholds; it also takes a results file as argument.
