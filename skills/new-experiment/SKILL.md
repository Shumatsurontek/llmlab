---
name: new-experiment
description: >
  Use when creating or running an experiment under `experiments/<axis>-<slug>/`, or before any training run.
  Do not use for literature work — use `review-literature` — and do not use to change `src/llmlab/`: a core
  change is its own unit of work, with its own tests.
allowed-tools: [Read, Write, Edit, Bash]
---

# Create and run one experiment

One experiment is one directory. Its id is its directory name; there is no global counter.

## Preconditions
- The hypothesis is falsifiable and written down **before** the run, with the number you expect.
- `config.toml` declares `tier = 0`. For tier 1–3, **stop and report blocked**: `llmlab run` writes a launch
  manifest and exits; a human launches paid compute.
- `uv run llmlab queue status` answers. If another run holds the slot, `llmlab run` waits up to 45 minutes and
  then exits with `queue timeout`; when that happens, **stop and report blocked**. Do not bypass the queue.

## Steps
1. `mkdir experiments/<axis>-<slug>` with axis in `core|data|tok|arch|opt|scale|rl|kern`.
2. Write `config.toml`. Every key is required; `max_steps * batch_size * context_length` must be
   `<= max_tokens`, or the config is rejected. Pick the kind:
   - `kind = "train"`: copy `experiments/core-byte-gpt-smoke/config.toml`. For a comparison, add one
     `[[variant]]` per run (`name`, `set = { "train.learning_rate" = 3e-3, "train.seed" = 1 }`), at most 64;
     `experiments/opt-adamw-weak-baseline/config.toml` is the example. Every arm gets at least 3 seeds.
   - `kind = "script"`: copy `experiments/data-minhash-lsh-parity/`. `run.py <input.json> <output.json>`
     reads `{"params", "seed"}` and writes one JSON object of metrics. Use it for anything that is not the
     core training loop.
3. Write `README.md` with `## Hypothesis`, `## Envelope`, `## Result` (leave "not run yet"),
   `## Does not show`, `## Verification`.
4. Experiment-specific code goes in the experiment directory and imports `llmlab`. For the 100 MB corpus,
   copy the `[data]` table of `experiments/core-fineweb-baseline/config.toml`; a script gets the file with
   `llmlab.data.text.fetch` and its documents by splitting on the separator.
5. `uv run llmlab run experiments/<axis>-<slug>` — expected: metrics printed, `results.json` created.
6. Fill `## Result` from `results.json`, including whether each hypothesis held. Put the analysis in a
   `report.py` next to the config, written before the run, and name it under `## Verification`.

## Result semantics
- Exit code 0 means the run completed inside its envelope. It does **not** mean the hypothesis held:
  read `beats_unigram_baseline` and your own criterion.
- Compare tokenizers in `val_bits_per_byte`, never in `val_loss_nats`: nats are per token.
- Arms that differ in `model.context_length` need one `train.eval_region_tokens` that is a multiple of
  every context length; the config is rejected otherwise. They are then scored on the same tokens.
- Do not compare `val_loss_nats` across corpora or across values of `eval_regions` / `eval_region_tokens`.
- A difference between two arms counts only if it exceeds the noise floor measured in
  `experiments/core-noise-floor/README.md`; quote that number next to the difference.
- Exit code 2 with `blocked:` means no result was written: envelope exceeded, device unavailable, queue timeout,
  divergence, or `results.json` already present.
- `results.json` is written once. A second run needs a new experiment directory. A sweep is all-or-nothing:
  if one run fails, no result is written.

## Context protection
- Do not paste `results.json` history into a report; quote the metrics block.

## Never
- Do not edit or delete a `results.json` (why: a result that can be rewritten is not evidence).
- Do not set `PYTORCH_ENABLE_MPS_FALLBACK`; a run that silently moves ops to CPU measures nothing.
- Do not raise `max_wall_seconds` after a failed run without stating the measured throughput that justifies it.

## Verification
- Prove the behaviour, not the build: `results.json` exists, `status` is `completed`, and the README `## Result`
  quotes its numbers.
- `scripts/check` passes.
