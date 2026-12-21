"""Experiment entry point: config -> bounded runs -> results.json written exactly once.

A `train` experiment is one run or a sweep of variants executed back to back under one accelerator slot.
A `script` experiment is the directory's own `run.py`, called as `run.py <input.json> <output.json>` in a
subprocess killed at `max_wall_seconds`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import torch

from llmlab.config import (
    KIND_TRAIN,
    TIER_LOCAL,
    RunConfig,
    ScriptConfig,
    expand_variants,
    kind_of,
    parse_script_config,
    read_table,
)
from llmlab.data.text import DatasetError, fetch, load_bpe_splits, load_splits
from llmlab.eval import NATS_TO_BITS, unigram_cross_entropy
from llmlab.gpu_queue import gpu_slot
from llmlab.models.gpt import GPT, count_parameters
from llmlab.runtime import (
    accelerator_allocated_bytes,
    fingerprint,
    release_accelerator_memory,
    resolve_device,
    seed_everything,
)
from llmlab.train import EnvelopeExceeded, TrainResult, build_optimizer, train

RESULTS_NAME = "results.json"
CONFIG_NAME = "config.toml"
SCRIPT_NAME = "run.py"
MANIFEST_NAME = "launch-manifest.json"
RESULTS_SCHEMA_VERSION = 2
SCRIPT_STDERR_TAIL_CHARS = 2000

Plan = list[tuple[str, dict, RunConfig]]
Splits = tuple[torch.Tensor, torch.Tensor, float]


class ResultsExist(RuntimeError):
    pass


class HumanLaunchRequired(RuntimeError):
    pass


class ExperimentMismatch(RuntimeError):
    pass


RUNNER_METRIC = "wall_seconds"


class ScriptFailed(RuntimeError):
    pass


def _fingerprints(experiment_dir: Path, root: Path) -> dict[str, str]:
    core = sorted((root / "src" / "llmlab").rglob("*.py"))
    local = sorted(experiment_dir.glob("*.py"))
    return {
        "core": fingerprint(core, root),
        "experiment_code": fingerprint(local, experiment_dir),
        "config": fingerprint([experiment_dir / CONFIG_NAME], experiment_dir),
        "lockfile": fingerprint([root / "uv.lock"], root),
    }


def _write_once(path: Path, payload: dict) -> None:
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps(payload, indent=2) + "\n")
    try:
        os.link(partial, path)
    except FileExistsError as error:
        raise ResultsExist(f"{path} already exists; results are immutable") from error
    finally:
        partial.unlink()


def _run_dir(root: Path, experiment: str) -> Path:
    directory = root / ".runs" / experiment
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _refuse_paid_tier(experiment: str, tier: int, table: dict, experiment_dir: Path, root: Path) -> None:
    if tier == TIER_LOCAL:
        return
    manifest = _run_dir(root, experiment) / MANIFEST_NAME
    manifest.write_text(
        json.dumps(
            {
                "experiment": experiment,
                "tier": tier,
                "config": table,
                "fingerprints": _fingerprints(experiment_dir, root),
                "command": f"uv run llmlab run experiments/{experiment}",
                "note": "tier >= 1 spends external compute; a human launches it and sets the budget",
            },
            indent=2,
        )
        + "\n"
    )
    raise HumanLaunchRequired(f"tier {tier} run not executed: a human must launch it; manifest at {manifest}")


def _splits_key(cfg: RunConfig) -> tuple:
    return (cfg.data.sha256, cfg.data.val_fraction, cfg.tokenizer, cfg.model.vocab_size)


def _tokenize(cfg: RunConfig) -> Splits:
    path = fetch(cfg.data)
    if cfg.tokenizer == "bpe":
        return load_bpe_splits(path, cfg.data.sha256, cfg.data.val_fraction, cfg.model.vocab_size)
    train_tokens, val_tokens = load_splits(path, cfg.data.val_fraction)
    return train_tokens, val_tokens, 1.0


def _load_splits(cfg: RunConfig) -> Splits:
    splits = _tokenize(cfg)
    needed = (cfg.model.context_length + 1, cfg.train.eval_region_tokens + 1)
    for tokens, need, role in zip(splits[:2], needed, ("training", "validation"), strict=True):
        if tokens.numel() <= need:
            raise DatasetError(
                f"{cfg.data.name}: the {role} split holds {tokens.numel()} tokens with tokenizer "
                f"{cfg.tokenizer!r} at vocabulary {cfg.model.vocab_size}, not enough for one span of {need}"
            )
    return splits


def _metrics(
    cfg: RunConfig, outcome: TrainResult, splits: Splits, parameters: int, allocated: int | None
) -> dict:
    train_tokens, val_tokens, bytes_per_token = splits
    baseline = unigram_cross_entropy(train_tokens, val_tokens, cfg.model.vocab_size)
    tokens_per_step = cfg.train.batch_size * cfg.model.context_length
    steady = (
        round(outcome.steady_steps * tokens_per_step / outcome.steady_seconds, 1)
        if outcome.steady_steps
        else None
    )
    return {
        "parameters": parameters,
        "steps": outcome.steps,
        "tokens_seen": outcome.tokens_seen,
        "wall_seconds": round(outcome.wall_seconds, 3),
        "tokens_per_second": round(outcome.tokens_seen / outcome.wall_seconds, 1),
        "train_tokens_per_second": round(outcome.tokens_seen / outcome.train_seconds, 1),
        "steady_tokens_per_second": steady,
        "last_train_loss_nats": outcome.last_train_loss,
        "val_loss_nats": outcome.final_val_loss,
        "bytes_per_token": bytes_per_token,
        "val_bits_per_byte": outcome.final_val_loss * NATS_TO_BITS / bytes_per_token,
        "unigram_baseline_nats": baseline,
        "unigram_baseline_bits_per_byte": baseline * NATS_TO_BITS / bytes_per_token,
        "beats_unigram_baseline": outcome.final_val_loss < baseline,
        "accelerator_allocated_bytes": allocated,
    }


def _run_training(plan: Plan, root: Path, wait_max_seconds: float, poll_seconds: float, out: TextIO) -> list:
    first = plan[0][2]
    device = resolve_device(first.device)
    splits: dict[tuple, Splits] = {}
    for _, _, cfg in plan:
        if _splits_key(cfg) not in splits:
            splits[_splits_key(cfg)] = _load_splits(cfg)
    runs = []
    with gpu_slot(first.experiment, root, wait_max_seconds, poll_seconds, out):
        for index, (name, overrides, cfg) in enumerate(plan):
            release_accelerator_memory(device)
            seed_everything(cfg.train.seed)
            model = GPT(cfg.model).to(device)
            data = splits[_splits_key(cfg)]
            outcome = train(
                model, data[0], data[1], cfg.model, cfg.train, device, time.monotonic, build_optimizer
            )
            metrics = _metrics(
                cfg, outcome, data, count_parameters(model), accelerator_allocated_bytes(device)
            )
            del model
            runs.append(
                {
                    "name": name,
                    "overrides": overrides,
                    "metrics": metrics,
                    "history": [dataclasses.asdict(point) for point in outcome.history],
                }
            )
            print(
                f"[run {index + 1}/{len(plan)}] {name}: val {metrics['val_loss_nats']:.4f} nats, "
                f"{metrics['val_bits_per_byte']:.4f} bits/byte, {metrics['wall_seconds']:.1f}s",
                file=out,
                flush=True,
            )
    return runs


def _run_script(
    cfg: ScriptConfig,
    experiment_dir: Path,
    root: Path,
    wait_max_seconds: float,
    poll_seconds: float,
    out: TextIO,
) -> list:
    script = experiment_dir / SCRIPT_NAME
    if not script.is_file():
        raise FileNotFoundError(f"{script} is required by kind = 'script'")
    directory = _run_dir(root, cfg.experiment)
    input_path, output_path = directory / "input.json", directory / "output.json"
    input_path.write_text(json.dumps({"params": cfg.params, "seed": cfg.seed}))
    output_path.unlink(missing_ok=True)
    slot = (
        gpu_slot(cfg.experiment, root, wait_max_seconds, poll_seconds, out)
        if cfg.uses_accelerator
        else nullcontext()
    )
    with slot:
        started = time.monotonic()
        try:
            done = subprocess.run(
                [sys.executable, str(script), str(input_path), str(output_path)],
                cwd=experiment_dir,
                capture_output=True,
                text=True,
                timeout=cfg.max_wall_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise EnvelopeExceeded(
                f"script exceeded its wall-clock envelope of {cfg.max_wall_seconds:.1f}s; no results written"
            ) from error
        elapsed = round(time.monotonic() - started, 3)
    if done.returncode != 0 or not output_path.is_file():
        raise ScriptFailed(
            f"{script} exited {done.returncode}; stderr tail: {done.stderr[-SCRIPT_STDERR_TAIL_CHARS:]}"
        )
    metrics = json.loads(output_path.read_text())
    if not isinstance(metrics, dict):
        raise ScriptFailed(f"{script} must write a JSON object, got {type(metrics).__name__}")
    if RUNNER_METRIC in metrics:
        raise ScriptFailed(f"{script} must not write {RUNNER_METRIC!r}: the runner measures it")
    metrics[RUNNER_METRIC] = elapsed
    return [{"name": "base", "overrides": {}, "metrics": metrics, "history": []}]


def run_experiment(
    experiment_dir: Path, root: Path, wait_max_seconds: float, poll_seconds: float, out: TextIO
) -> dict:
    table = read_table(experiment_dir / CONFIG_NAME)
    kind = kind_of(table)
    plan = expand_variants(table) if kind == KIND_TRAIN else []
    script = None if kind == KIND_TRAIN else parse_script_config(table)
    experiment, tier = table["experiment"], table["tier"]
    if experiment != experiment_dir.name:
        raise ExperimentMismatch(f"config experiment {experiment!r} != directory {experiment_dir.name!r}")
    results_path = experiment_dir / RESULTS_NAME
    if results_path.exists():
        raise ResultsExist(f"{results_path} already exists; results are immutable, create a new experiment")
    _refuse_paid_tier(experiment, tier, table, experiment_dir, root)
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    fingerprints_at_start = _fingerprints(experiment_dir, root)
    if script is None:
        runs = _run_training(plan, root, wait_max_seconds, poll_seconds, out)
        device = plan[0][2].device
    else:
        runs = _run_script(script, experiment_dir, root, wait_max_seconds, poll_seconds, out)
        device = "accelerator" if script.uses_accelerator else "cpu"
    payload = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "experiment": experiment,
        "kind": kind,
        "tier": tier,
        "status": "completed",
        "started_at": started_at,
        "runs": runs,
        "environment": {
            "device": device,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "fingerprints": fingerprints_at_start,
    }
    _write_once(results_path, payload)
    return payload
