"""Repeat the load test in pairs whose order alternates, so that load and position can be told apart."""

import json
import multiprocessing
import sys
import time
from pathlib import Path

import torch

from llmlab.config import RunConfig, parse_config
from llmlab.data.text import fetch, load_splits
from llmlab.models.gpt import GPT
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import build_optimizer, train

EXPERIMENT = "core-load-order-replication"
BURNERS_MAX = 32
BURN_ITERATIONS_MAX = 100_000_000
BURN_MATRIX_SIDE = 256
BURNER_JOIN_SECONDS = 10.0
CONDITIONS = ("quiet", "loaded")
RUNS_MAX = 48


def burn(stop_at: float) -> None:
    matrix = torch.randn(BURN_MATRIX_SIDE, BURN_MATRIX_SIDE)
    for _ in range(BURN_ITERATIONS_MAX):
        if time.monotonic() > stop_at:
            return
        matrix = torch.tanh(matrix @ matrix / BURN_MATRIX_SIDE)


def start_burners(count: int, seconds: float) -> list:
    assert 1 <= count <= BURNERS_MAX, f"burners {count} outside [1, {BURNERS_MAX}]"
    context = multiprocessing.get_context("spawn")
    stop_at = time.monotonic() + seconds
    burners = [context.Process(target=burn, args=(stop_at,), daemon=True) for _ in range(count)]
    for burner in burners:
        burner.start()
    return burners


def stop_burners(burners: list) -> None:
    for burner in burners:
        burner.terminate()
    for burner in burners:
        burner.join(BURNER_JOIN_SECONDS)
        assert not burner.is_alive(), "a CPU burner survived termination"


def run_config(params: dict, seed: int) -> RunConfig:
    return parse_config(
        {
            "experiment": EXPERIMENT,
            "kind": "train",
            "tier": 0,
            "device": params["device"],
            "tokenizer": "byte",
            "model": params["model"],
            "data": params["data"],
            "train": params["train"] | {"seed": seed},
        }
    )


def pair_order(seed: int, repeat: int) -> tuple:
    return CONDITIONS if (seed + repeat) % 2 == 0 else CONDITIONS[::-1]


def run_one(
    condition: str, seed: int, repeat: int, position: int, params: dict, splits: tuple, device: torch.device
) -> dict:
    cfg = run_config(params, seed)
    burners = start_burners(params["burners"], cfg.train.max_wall_seconds) if condition == "loaded" else []
    try:
        release_accelerator_memory(device)
        seed_everything(seed)
        model = GPT(cfg.model).to(device)
        outcome = train(
            model, splits[0], splits[1], cfg.model, cfg.train, device, time.monotonic, build_optimizer
        )
    finally:
        stop_burners(burners)
    tokens_per_step = cfg.train.batch_size * cfg.model.context_length
    return {
        "condition": condition,
        "seed": seed,
        "repeat": repeat,
        "position": position,
        "val_loss_nats": outcome.final_val_loss,
        "history_val_loss_nats": [point.val_loss for point in outcome.history],
        "steady_tokens_per_second": round(outcome.steady_steps * tokens_per_step / outcome.steady_seconds, 1),
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    device = resolve_device(params["device"])
    probe = run_config(params, request["seed"])
    splits = load_splits(fetch(probe.data), probe.data.val_fraction)
    plan = [
        (condition, seed, repeat, position)
        for repeat in range(params["repeats"])
        for seed in params["seeds"]
        for position, condition in enumerate(pair_order(seed, repeat))
    ]
    assert len(plan) <= RUNS_MAX, f"{len(plan)} runs exceed the bound of {RUNS_MAX}"
    first = [condition for condition, _, _, position in plan if position == 0]
    assert first.count("quiet") == first.count("loaded"), "the pairs are not balanced between the two orders"
    runs = [run_one(*step, params, splits, device) for step in plan]
    Path(output_path).write_text(json.dumps({"burners": params["burners"], "condition_runs": runs}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
