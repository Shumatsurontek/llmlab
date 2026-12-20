# Architecture

<!-- doc-covers: src/llmlab, tools -->
<!-- doc-verified: 0a4f42f -->

## Layout

| path | role | written by |
|---|---|---|
| `src/llmlab/` | shared core: config, data, tokenizers, models, training, evaluation, run entry point | one unit of work per change |
| `experiments/<axis>-<slug>/` | one experiment: `config.toml`, `README.md`, optional local code, `results.json` | the agent that owns the experiment |
| `research/axes/<nn>-<slug>/` | one axis survey: `README.md`, `papers.toml`, `repos.toml`, `backlog.toml` | the agent that owns the axis |
| `tools/` | repository rules, scoped test selection, reference resolver | one unit of work per change |
| `skills/` | on-demand procedures; `.claude/skills` and `.agents/skills` are symlinks to it | — |

Nothing aggregated is versioned. The experiment table comes from `uv run llmlab index`. Two agents never need
to write the same file, so parallel worktrees merge without conflicts as long as each stays in its directory.

## A run

`llmlab run <dir>` does, in order: load and validate `config.toml` (every key required); refuse if
`results.json` exists; refuse and write a launch manifest under `.runs/` if `tier` is not 0; execute according
to `kind`; write `results.json` once with one entry per run, the environment and fingerprints of the core
code, the experiment code, the config and `uv.lock`.

| `kind` | what runs | sweep |
|---|---|---|
| `train` | the core training loop: resolve the device (no fallback), fetch the dataset by checksum, tokenize, take the accelerator slot once for the whole experiment, train each run inside its step, token and wall-clock envelope | optional `[[variant]]` tables, each `name` plus `set = { "section.key" = value }` over `model`, `data`, `train` and `tokenizer`; at most 64 |
| `script` | `run.py` of the experiment directory, as `python run.py <input.json> <output.json>` in a subprocess killed at `max_wall_seconds`; the JSON object it writes becomes the metrics; takes the accelerator slot only if `uses_accelerator` | none: the script loops itself and reports per-arm metrics |

Results schema 2: `runs` is a list of `{name, overrides, metrics, history}`. A config without variants yields
one run named `base`. If any run of a sweep fails, nothing is written. Every `train` run reports
`val_loss_nats` per token and `val_bits_per_byte`, the only loss comparable across tokenizers.

Exit code 0 means completed inside the envelope. Exit code 2 with `blocked:` means an operating error and no
result. Any other exit is a bug.

## Shared between worktrees

| resource | location | protection |
|---|---|---|
| accelerator | `~/.cache/llmlab/gpu.lock` | kernel `flock`, released when the holder dies; wait bounded at 45 min |
| datasets | `~/.cache/llmlab/datasets/<sha256>` | per-file `flock` with a wait bounded at 10 min, write to `.partial` then atomic rename |
| git stash | shared stack | no bare `stash` |

Per worktree: `.venv/`, `.runs/`. `LLMLAB_CACHE` moves the shared cache; tests set it to a temporary directory.

## Adding to the core

- A new model or tokenizer goes under `src/llmlab/models/` or `src/llmlab/tokenizers/` with a test file
  containing at least one test named `*parity*` or `*closed_form*`: equality with a reference implementation,
  or with a value derived by hand.
- A new config field has no default. Existing experiment configs must then be updated in the same change,
  because a missing key is an error.
- Programmer errors are `assert`. Operating errors are typed exceptions listed in `OPERATING_ERRORS` in
  `src/llmlab/cli.py`; an exception missing from that list is treated as a bug and shows a traceback.

## Known limits

- One model family (`GPT`), two tokenizers (`byte`, `bpe`), one dataset loader (single text file held in
  memory). The BPE trainer is a numpy loop: 14 s for 2,048 entries on 1 MB, not meant for large corpora.
- A sweep is sequential and all-or-nothing: 54 runs that fail on the 53rd leave no result.
- `accelerator_allocated_bytes` is the driver's allocation after a run, caches included, not a peak.
- The training loop calls `loss.item()` every step, which synchronises the device; measured throughput is a
  floor, not a tuned figure.
- Evaluation uses evenly spaced windows of the validation split, not the whole split, and the windows
  depend on `train.batch_size` and `model.context_length`: two arms that differ on either are scored on
  different subsets. No experiment does that yet; one that does needs a fixed evaluation set first.
- Fingerprints are taken when a run starts. Results written before that change (`core-noise-floor` and
  earlier) were stamped at the end; `core-noise-floor/README.md` records the one case where it matters.
- MPS runs are not bit-reproducible; only CPU determinism is tested. The measured spread is in
  `experiments/core-noise-floor/`.
- `data/minhash.py` hashes with a 2-universal family; structured ids must go through `mix_ids` first
  (`experiments/data-minhash-lsh-parity/`, `experiments/data-minhash-mixed-ids/`).
- `fingerprints.core` hashes every file of `src/llmlab/`, so any core change, including formatting, makes an
  old result's fingerprint differ from the current tree. That is the intent: it identifies the producing code.
