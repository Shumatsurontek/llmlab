# Research program

Aim: be able to design, implement, train, optimise and analyse language models end to end, from raw data to
trained model and from gradient updates to scaling curves, without depending on any single proprietary tool.
The source brief is kept verbatim in `research/brief.original.md`.

The brief opens with a description of an Anthropic policy on AI-development assistance. It was checked
against Anthropic's own pages on 2026-12-20: the announcement is real and the brief reports it accurately but
incompletely. `research/axes/09-restrictions/` holds the ledger, with confirmed facts, press reports,
interpretations and scenarios kept apart. Two consequences shape how this lab works:

- The five areas the announcement names are axes 01 to 05. Assistance from the most capable models on them is
  expected to be served by an earlier model, so the lab's knowledge has to live in this repository, as tests,
  runs and resolved references, rather than in any assistant's answers.
- Models already released carry training changes that limit their skill on pretraining methods, architectures
  and kernels. An agent's statement on those subjects is a lead to check, never a source.

Nothing here is about working around a safeguard. The aim is independent competence.

## Axes

| axis | directory | experiment prefix | deliverable |
|---|---|---|---|
| pretraining data | `research/axes/01-pretraining-data/` | `data-` | reproducible corpus pipeline with quality and duplication metrics |
| tokenizers | `research/axes/02-tokenizers/` | `tok-` | tokenizers written from scratch and a comparative benchmark |
| architectures | `research/axes/03-architectures/` | `arch-` | small-model library with reproducible comparisons |
| optimizers | `research/axes/04-optimizers/` | `opt-` | optimizer benchmark at equal compute |
| scaling laws | `research/axes/05-scaling-laws/` | `scale-` | empirical scaling study with fitted curves |
| RL and post-training | `research/axes/06-rl-post-training/` | `rl-` | post-training pipeline on verifiable tasks |
| GPU kernels and systems | `research/axes/07-gpu-kernels/` | `kern-` | benchmarked kernels with hardware analysis |
| open ecosystem | `research/axes/08-open-ecosystem/` | `core-` | map of what can be rebuilt independently, with licences |
| restrictions | `research/axes/09-restrictions/` | — | sourced ledger of lab policies: confirmed, reported, interpretation, scenario |

Each axis directory holds the state of the art (`README.md`), its sources (`papers.toml`, `repos.toml`) and
its proposed experiments with envelopes (`backlog.toml`).

## Levels

1. **Foundations** — derive the mechanism on paper: attention, tokenization, optimizer updates, the
   pretraining objective, scaling laws. Evidence: a note in the axis README with the equations, cited.
2. **Implementation** — rebuild the component in `src/llmlab/` with a parity or closed-form test. Evidence:
   the test. The baseline exists: byte tokenizer, decoder-only GPT, bounded training loop, evaluation.
3. **Original research** — a falsifiable hypothesis, a prediction written before the run, a run inside a
   declared envelope, and a statement of what the result does not show. Evidence: an experiment directory.

A level-3 question on a component is not opened before its level-2 test exists: without the parity test, a
surprising result cannot be told apart from a bug.

## Picking work

1. Read the axis `backlog.toml`. Entries with `tier = 0` can be run by an agent on this machine; higher tiers
   need the owner.
2. One experiment per agent per worktree. Create it with the `new-experiment` skill.
3. Prefer the experiment that removes an unknown several others depend on. The first two are done:
   `core-throughput-ladder` (what a run costs) and `core-noise-floor` (what a difference means).
4. Before running a backlog entry, check its wall clock against `scripts/backlog-envelopes` and its
   threshold against the noise floor. A threshold below the floor needs more seeds, longer runs or a new
   threshold; write that change in the experiment's README, not in the backlog.

`research/ROADMAP.md` orders the first weeks.

## Standards of evidence

- A technical claim carries a citation key resolved by `scripts/verify-refs`, or a run in this
  repository. A resolved citation proves the paper exists under that title, not that it supports the sentence.
- Numbers from papers are quoted from the paper, never recalled.
- A comparison is a sweep: every arm has at least 3 seeds, and a difference counts only above the noise
  floor measured in `experiments/core-noise-floor/` (0.023 nats per byte for 3-seed means at the smoke
  configuration).
- A hypothesis that fails is recorded as failed, with the prediction that was made.
- Results at 1–100 M parameters are evidence about mechanisms. Whether they hold at frontier scale is a
  separate question that this lab cannot answer on tier 0, and each experiment says so.

## Generated views

Nothing aggregated is committed, so parallel agents never edit the same file.

- `uv run llmlab index` — table of experiments and results.
- `scripts/list-refs` — papers and repositories across axes, by priority, with their verification status.
- `scripts/backlog-envelopes` — each backlog entry's wall clock next to the one the measured ladder gives.

## Where the brief's deliverables live

| deliverable asked by the brief | where | state |
|---|---|---|
| summary of the Anthropic restrictions; detail by area; how they may evolve | `research/axes/09-restrictions/` | written, sourced |
| state of the art per area | `README.md` of axes 01 to 08 | written; references resolved, claims not independently reviewed |
| prioritised list of papers; list of repositories | `scripts/list-refs` | 100 papers, 40 repositories |
| comparison of frameworks and tools | `research/axes/08-open-ecosystem/` | written |
| roadmap | `research/ROADMAP.md` | four weeks detailed, then monthly milestones |
| practical projects | `backlog.toml` of each axis, `experiments/` | 47 proposed experiments with envelopes; ordered by tier, not ranked by difficulty; `uv run llmlab index` lists those run |
| budget and infrastructure | `docs/COMPUTE.md`, `scripts/backlog-envelopes` | tier 0 measured at four model sizes; backlog estimates not yet rewritten, 17 of 34 differ from the ladder by more than 2x; no tier 1–3 figure |
| skills to acquire | "Skills required" in each axis README | per axis; no consolidated priority list |
| original research directions | "Known limits and controversies" in each axis README | raw material only; no ranked list |
