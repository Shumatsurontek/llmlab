# Agent rules and their executors

<!-- doc-covers: none -->

A rule without an executor is a suggestion. Every rule of `AGENTS.md` is listed here with the mechanism that
enforces it, or is marked `advisory`. `check:<name>` is a function registered in `tools/repo_checks.py`,
`test:<file>::<name>` is a pytest test, `script:<path>` is an executable. `check:rule-registry` verifies that
each executor named here exists and that every registered check is named by a rule.

There is no remote and no CI: the reference executor is `scripts/check`, run by hand and by
`.githooks/pre-commit`. The hook checks the working tree, not only staged files, and can be bypassed with
`--no-verify`; it is a convenience, not a boundary.

| id | rule | executor | status |
|---|---|---|---|
| R1 | `uv` only, one lockfile | `check:single-package-manager` | enforced |
| R2 | `AGENTS.md` at most 3072 bytes; `CLAUDE.md` is a pointer | `check:context-budget` | enforced |
| R3 | every path in `AGENTS.md` exists; every rule phrase in `scripts/agents-rules.txt` survives a rewrite | `check:agents-pointers` | enforced |
| R4 | an experiment is one directory with a valid config and a README stating hypothesis, envelope, result, limits, verification | `check:experiments` | enforced |
| R5 | results are written once | `check:results-immutable` `test:tests/test_run.py::test_second_run_refuses_to_overwrite_existing_results` | enforced |
| R6 | no config field has a default; unknown or missing keys are errors | `test:tests/test_config.py::test_no_config_field_has_a_default_so_every_run_states_its_choices` `test:tests/test_config.py::test_unknown_key_is_rejected_instead_of_ignored` `test:tests/test_config.py::test_missing_key_is_rejected_instead_of_defaulted` | enforced |
| R7 | every run is bounded in steps, tokens and wall clock; a violated bound raises | `test:tests/test_config.py::test_planned_tokens_above_max_tokens_is_rejected_before_any_compute` `test:tests/test_train.py::test_exceeding_the_wall_clock_envelope_raises_instead_of_truncating` `test:tests/test_run.py::test_script_exceeding_its_wall_bound_is_killed_and_leaves_no_results` | enforced |
| R8 | every core module has a test file; models and tokenizers have a parity or closed-form test | `check:modules-have-tests` | enforced |
| R9 | reference files are well formed, keys are unique, every `[@key]` is defined, a `confirmed` claim has a primary source | `check:references` | enforced |
| R10 | a cited reference has been resolved against its registry and is not rejected | `check:references-verified` `script:scripts/verify-refs` | enforced |
| R11 | one accelerator run at a time on the machine; the wait is bounded | `test:tests/test_gpu_queue.py::test_second_run_times_out_with_a_blocked_report_instead_of_waiting_forever` | enforced |
| R12 | no silent fallback to another device | `test:tests/test_runtime.py::test_unavailable_mps_raises_instead_of_falling_back_to_cpu` `test:tests/test_runtime.py::test_mps_with_silent_op_fallback_enabled_is_refused` | enforced |
| R13 | agents run tier 0 only; a paid tier produces a manifest for a human | `test:tests/test_run.py::test_paid_tier_is_never_executed_and_leaves_a_manifest_for_a_human` | enforced |
| R14 | no secrets in the tree | `script:scripts/check` | enforced |
| R15 | each doc declares what it covers and when it was last verified; a stale doc carries the banner | `check:doc-freshness` | enforced |
| R16 | skills have one source, mirrors are symlinks, each skill has triggers, a hard stop and a verification | `check:skills` | enforced |
| R17 | this registry is consistent with the code | `check:rule-registry` | enforced |
| R18 | lint and format | `script:scripts/check` | enforced |
| R19 | datasets are pinned by checksum and fetched over https or from a local file; the wait on a concurrent download is bounded | `test:tests/test_data_text.py::test_checksum_mismatch_raises_and_leaves_nothing_in_the_cache` `test:tests/test_data_text.py::test_plain_http_is_refused` `test:tests/test_data_text.py::test_fetch_gives_up_with_a_blocked_report_when_another_session_holds_the_download` | enforced |
| R20 | the why goes in the commit message, a test name or an assertion message, not in a code comment | review | advisory |
| R21 | never commit or push without the owner's explicit go | review | advisory |
| R22 | the hypothesis and the expected number are written before the run | review | advisory |
| R23 | a sweep is bounded at 64 runs; a malformed or out-of-envelope variant is rejected before any compute; a failed run leaves no partial result | `test:tests/test_config.py::test_duplicate_variant_names_and_oversized_sweeps_are_rejected` `test:tests/test_config.py::test_malformed_or_out_of_envelope_variant_is_rejected_before_any_compute` `test:tests/test_run.py::test_script_that_fails_or_writes_nothing_leaves_no_results` | enforced |
| R24 | a difference between two arms is read against the measured noise floor (`experiments/core-noise-floor/`); every compared arm has at least 3 seeds | review | advisory |

## What the executors do not cover

- R5: the check protects results committed on `master`. A result that was never committed can be deleted and
  rerun; the fingerprints inside `results.json` then identify the code that produced the new one.
- R10: `verified` means the identifier resolves and the title matches. It does not mean the sentence carrying
  the citation is supported by the paper.
- R13: the tier is declared by the config. A config that declares `tier = 0` and points at a remote device is
  not detected; no remote device is reachable from this machine today.
- R24: nothing checks the seed count. A timing sweep such as `core-throughput-ladder` legitimately has one
  run per arm, so the rule cannot be a blanket check on variants; `tok-vocab-small-corpus` was run with two
  seeds per arm and says so.
- R21: nothing technical prevents a commit. There is no remote, so nothing can be pushed.

## Deferred, each with its trigger

| deferred | trigger |
|---|---|
| CI workflow, PR template, PR body check | a git remote is added |
| corpus of coding-agent evals (real fix commits with a failing parent) | the history holds 20 fix commits |
| disposable VM per task | first experiment that needs an NVIDIA GPU (Triton and CUDA do not run on this machine) |
| AI contribution policy | first outside contributor |
| versioned branch-protection rules | a git remote is added |
