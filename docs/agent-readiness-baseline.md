# Agent-readiness baseline

<!-- doc-covers: none -->

Taken on 2026-12-20, before the first commit of the lab and after the first day of runs. Redo quarterly
and compare.

## Always-loaded context

| file | bytes | budget |
|---|---|---|
| `AGENTS.md` | 2849 | 3072 |
| `CLAUDE.md` | 92 | pointer, at most 10 lines |

No other instruction file exists. No rule is duplicated between files: `CLAUDE.md` only imports `AGENTS.md`.

## Rules

24 rules in `docs/agent-rules.md`: 20 enforced, 4 advisory (83 % enforced).

## Commands

| command | what | duration, warm |
|---|---|---|
| `uv run pytest` | 182 tests | 3 s |
| `uv run python -m tools.repo_checks` | 11 repository checks | under 1 s |
| `uv run llmlab run experiments/core-byte-gpt-smoke` | one tier-0 training run | 34–38 s |
| `uv run llmlab run` on a sweep | one run per `[[variant]]`, sequential, one queue slot | 35 s per run at 0.85M parameters; 54 runs in about 32 min |
| `scripts/backlog-envelopes` | backlog wall clocks against the measured ladder | under 1 s |
| `scripts/verify-refs` | resolves references over the network | bounded: 10 arXiv, 40 Crossref, 50 GitHub requests |

Cold start is `uv sync --frozen`, dominated by downloading PyTorch.

## Shared between concurrent sessions

| resource | isolation |
|---|---|
| accelerator | machine-wide kernel lock, wait bounded at 45 min |
| dataset cache `~/.cache/llmlab` | per-file lock, atomic rename |
| `.venv/`, `.runs/` | per worktree |
| git stash stack, `core.hooksPath` | shared by all worktrees of the repository |
| arXiv, Crossref and GitHub rate limits | shared; `scripts/verify-refs` is run by one session at a time, by convention |
| network ports | none used |

## Irreversible or external actions

| action | who can do it today |
|---|---|
| push, publish | nobody: the repository has no remote |
| paid compute | nobody: no cloud credential exists on this machine for the lab; `llmlab run` refuses tier 1–3 |
| upload of data or weights | nobody: no credential |
| overwrite of a committed result | blocked by `check:results-immutable` in the gate, bypassable with `--no-verify` |

When a remote or a cloud account is added, this table is the list of boundaries to enforce with scoped
credentials rather than prose.

## History

One commit, none by an agent. Share of agent commits and their revert rate: not measurable yet.

## Metrics to track

| metric | value on 2026-12-20 |
|---|---|
| always-loaded context | 2941 bytes |
| enforced rules | 83 % |
| docs stale without banner | 0 |
| references cited but unresolved | see `scripts/verify-refs` output |
| median queue wait | not measured |
| accelerator use outside the queue | 1 observed on day one; target 0 |
| agent commit share, revert rate | not measurable yet |

## Incidents on day one

| what happened | guard added |
|---|---|
| A survey agent timed optimizers on the accelerator outside the queue and quoted the figures in `research/axes/04-optimizers/README.md`, where they are labelled as informal. | A `Never` line in the `review-literature` skill. Prose only: nothing technical stops a process from importing PyTorch. |
| The first harness ran one configuration per experiment, while almost every backlog entry is a comparison over arms and seeds. | `[[variant]]` sweeps and `kind = "script"`, results schema 2; the smoke run was rerun under it. |
| A pre-registered prediction (BPE overfits a 1 MB corpus) was wrong; the run said so in one pass because the prediction was written first. | None needed: this is rule R22 working. |
| An independent review of the core found 7 defects, none changing a recorded loss: fingerprints stamped at the end of a run, a tokenized cache blind to tokenizer code changes, a script timer that included the queue wait, a step timer closed without a device sync, `max_bytes` ignored on a cache hit, a stale CUDA peak, and validation windows that depend on batch size. | Six fixed with a test each; the last is a documented limit and a hard stop in the `new-experiment` skill. |
| The first commit ran the gate from the pre-commit hook; two tests called `git init` in a temporary directory while the hook's `GIT_DIR` was exported, which marked the shared repository `bare` and broke git in every worktree until the setting was restored. Nothing was lost. | `scripts/check` unsets the hook's git variables, every git call of the gate and of the tests uses an environment without them, and a test replays the situation on a throwaway repository. |
| A survey agent took the illustrative envelope of the skill's example for a measured throughput. | The skill now says the example is a format, and names the one measured figure. The axis was corrected. |
| `scripts/verify-refs` lost every result when GitHub rate-limited it. | It now records what resolved and exits `blocked` for the rest. |
| Nine survey agents launched at once exhausted the account's usage limit mid-run. | None in the repository; launch surveys in small batches. |

## Known gaps

- `doc-verified` in `docs/ARCHITECTURE.md` and `docs/COMPUTE.md` names the initial empty commit, because the
  code they describe is not committed yet. Bump both to the first commit that contains the lab.
- The gate runs locally only. Until a remote exists, nothing stops a commit made with `--no-verify`.
- No eval corpus for the coding agent itself; see the deferred list in `docs/agent-rules.md`.
