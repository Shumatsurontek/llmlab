# AGENTS.md
Personal LLM research lab: data, tokenizers, architectures, optimizers, scaling, post-training, kernels.
This file is loaded into every agent's context: keep it short, put detail behind a pointer.

## Read on demand
- `docs/ARCHITECTURE.md` — before changing anything under `src/llmlab/`.
- `docs/COMPUTE.md` — before sizing an experiment or proposing paid compute.
- `docs/agent-rules.md` — before adding, changing or dropping a rule; it names each rule's executor.
- `research/PROGRAM.md` — before picking what to work on.
- skill `new-experiment` — before creating or running anything under `experiments/`.
- skill `add-reference` — before citing a source with `[@key]`.
- skill `review-literature` — before writing an axis survey under `research/axes/`.

## Units of work
- One unit of work is one directory: an experiment is `experiments/<axis>-<slug>/`, an axis survey is
  `research/axes/<nn>-<slug>/`. Never add a shared counter, index or append-only list.
- `src/llmlab/` is the only shared code. Experiment-specific code stays in the experiment directory.
  A core change is its own unit of work, with its own tests.

## Tooling
- `uv` only. Gate: `scripts/check`. Scoped tests: `scripts/test-changed`.
- Training runs only through `uv run llmlab run`; it queues on the machine-wide accelerator slot.
  On `queue timeout`, stop and report blocked.

## Invariants
- No config field has a default; unknown or missing keys are errors.
- Every loop, wait and budget has a named bound; a violated bound raises, it never truncates silently.
- Results are written once. Never edit or delete a results file.
- No silent fallback: a missing device, cache or tool is a blocked report, not a degraded run.
- Every from-scratch component has a parity test against a reference implementation or a closed form.

## Evidence
- A claim needs a run or a resolved reference. Write the hypothesis and the expected number before the run.
- Cite only keys that `scripts/verify-refs` resolved. Never write a reference from memory.
- A comparison is a multi-seed sweep read against `experiments/core-noise-floor/`; a failed hypothesis is
  recorded as failed.
- Small-scale results demonstrate mechanisms; say what they do not show.
- Put the why in the commit message, the test name or the assertion message, not in a code comment.

## Specs
- Trust the banner under a doc's title, not its prose; `doc-verified` dates the last real check.

## git
- Many agents work here in parallel worktrees. Never commit or push without the owner's explicit go.
- Never `reset --hard`, never delete work you did not write, no bare `stash`.

## Boundaries
- Agents run tier 0 only (this machine). Tier 1–3 spends money: `llmlab run` writes a launch manifest
  and a human launches it.
- Agents never publish: no push, no upload of data or weights.
