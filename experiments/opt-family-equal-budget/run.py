"""Tune five optimizers on learning-rate grids of equal size and width, then repeat each best trial."""

import itertools
import json
import math
import sys
import time
from pathlib import Path

import torch
from optimizers import ARM_ADAMW, BUILDERS, state_bytes, verify

from llmlab.config import RunConfig, TrainConfig, parse_config
from llmlab.data.text import fetch, load_splits
from llmlab.eval import NATS_TO_BITS, unigram_cross_entropy
from llmlab.models.gpt import GPT, count_parameters
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import TrainingDiverged, train

EXPERIMENT = "opt-family-equal-budget"
RUNS_MAX = 50
GRID_STEP_RELATIVE_TOLERANCE = 1e-9
PARAMS_KEYS = {"device", "tuning_seed", "confirmation_seeds", "arms", "model", "data", "train"}
SHARED_ARM_KEYS = ("learning_rates", "weight_decay")
PHASE_TUNING = "tuning"
PHASE_CONFIRMATION = "confirmation"
NON_FINITE_VALIDATION = "non-finite validation loss after the last step"


def run_config(params: dict, seed: int, learning_rate: float, weight_decay: float) -> RunConfig:
    return parse_config(
        {
            "experiment": EXPERIMENT,
            "kind": "train",
            "tier": 0,
            "device": params["device"],
            "tokenizer": "byte",
            "model": params["model"],
            "data": params["data"],
            "train": params["train"]
            | {"seed": seed, "learning_rate": learning_rate, "weight_decay": weight_decay},
        }
    )


def require_equal_budget(params: dict) -> int:
    """Refuse a configuration in which one arm is tuned more, or over a wider range, than another."""
    arms, seeds = params["arms"], [params["tuning_seed"], *params["confirmation_seeds"]]
    assert set(arms) <= set(BUILDERS), f"unknown arms {sorted(set(arms) - set(BUILDERS))}"
    assert ARM_ADAMW in arms, "the AdamW arm is the reference every hypothesis is read against"
    assert len(set(seeds)) == len(seeds), f"tuning and confirmation seeds must differ, got {seeds}"
    grids = {arm: table["learning_rates"] for arm, table in arms.items()}
    sizes = {len(grid) for grid in grids.values()}
    assert len(sizes) == 1, f"every arm gets the same number of tuning trials, got {sorted(sizes)}"
    reference = next(iter(grids.values()))
    assert len(reference) >= 2, "a grid needs at least two learning rates"
    step = reference[1] / reference[0]
    assert step > 1.0, "learning rates are listed in increasing order"
    for arm, grid in grids.items():
        for low, high in itertools.pairwise(grid):
            assert math.isclose(high / low, step, rel_tol=GRID_STEP_RELATIVE_TOLERANCE), (
                f"arm {arm!r}: consecutive rates {low} and {high} are not a factor {step} apart; "
                "every grid has the same logarithmic spacing and width"
            )
    planned = len(arms) * (len(reference) + len(params["confirmation_seeds"]))
    assert planned <= RUNS_MAX, f"{planned} runs planned, the experiment is bounded at {RUNS_MAX}"
    baseline = params["train"]
    assert baseline["learning_rate"] in grids[ARM_ADAMW], (
        "the AdamW grid must hold the recorded baseline rate"
    )
    assert arms[ARM_ADAMW]["weight_decay"] == baseline["weight_decay"], (
        "the AdamW arm must use the recorded baseline weight decay"
    )
    return planned


def run_one(
    arm: str,
    table: dict,
    learning_rate: float,
    seed: int,
    phase: str,
    params: dict,
    splits: tuple[torch.Tensor, torch.Tensor],
    unigram_nats: float,
    device: torch.device,
) -> dict:
    cfg = run_config(params, seed, learning_rate, table["weight_decay"])
    options = {key: value for key, value in table.items() if key not in SHARED_ARM_KEYS}
    release_accelerator_memory(device)
    seed_everything(seed)
    model = GPT(cfg.model).to(device)
    built: list[torch.optim.Optimizer] = []

    def make_optimizer(module: torch.nn.Module, train_cfg: TrainConfig) -> torch.optim.Optimizer:
        built.append(BUILDERS[arm](module, train_cfg, options))
        return built[-1]

    record = {
        "arm": arm,
        "phase": phase,
        "learning_rate": learning_rate,
        "weight_decay": table["weight_decay"],
        "seed": seed,
        "parameters": count_parameters(model),
    }
    try:
        outcome = train(
            model, splits[0], splits[1], cfg.model, cfg.train, device, time.monotonic, make_optimizer
        )
    except TrainingDiverged as error:
        return record | diverged(str(error))
    if not math.isfinite(outcome.final_val_loss):
        return record | diverged(NON_FINITE_VALIDATION)
    assert len(built) == 1, "the training loop builds exactly one optimizer per run"
    bytes_per_step = cfg.train.batch_size * cfg.model.context_length
    steady = outcome.steady_steps > 0
    return record | {
        "diverged": False,
        "divergence": None,
        "val_loss_nats": outcome.final_val_loss,
        "val_bits_per_byte": outcome.final_val_loss * NATS_TO_BITS,
        "beats_unigram_baseline": outcome.final_val_loss < unigram_nats,
        "last_train_loss_nats": outcome.last_train_loss,
        "steady_bytes_per_second": (
            round(outcome.steady_steps * bytes_per_step / outcome.steady_seconds, 1) if steady else None
        ),
        "steady_ms_per_step": (
            round(1000.0 * outcome.steady_seconds / outcome.steady_steps, 3) if steady else None
        ),
        "train_wall_seconds": round(outcome.wall_seconds, 3),
        "optimizer_state_bytes": state_bytes(built[0]),
        "history": [[point.step, point.train_loss, point.val_loss] for point in outcome.history],
    }


def diverged(reason: str) -> dict:
    return {
        "diverged": True,
        "divergence": reason,
        "val_loss_nats": None,
        "val_bits_per_byte": None,
        "beats_unigram_baseline": None,
        "last_train_loss_nats": None,
        "steady_bytes_per_second": None,
        "steady_ms_per_step": None,
        "train_wall_seconds": None,
        "optimizer_state_bytes": None,
        "history": None,
    }


def best_trial(trials: list[dict]) -> dict | None:
    """The finite trial of lowest validation loss; the lower learning rate wins an exact tie."""
    finite = [trial for trial in trials if not trial["diverged"]]
    if not finite:
        return None
    return min(finite, key=lambda trial: (trial["val_loss_nats"], trial["learning_rate"]))


def announce(done: int, planned: int, run: dict) -> None:
    loss = "diverged" if run["diverged"] else f"{run['val_loss_nats']:.4f} nats"
    trial = f"{run['arm']} {run['phase']} lr={run['learning_rate']} seed={run['seed']}"
    print(
        f"[{done}/{planned}] {trial}: {loss}",
        file=sys.stderr,
        flush=True,
    )


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    assert set(params) == PARAMS_KEYS, f"params must hold exactly {sorted(PARAMS_KEYS)}, got {sorted(params)}"
    planned = require_equal_budget(params)
    probe = run_config(
        params, params["tuning_seed"], params["train"]["learning_rate"], params["train"]["weight_decay"]
    )
    torch.manual_seed(request["seed"])
    checks = verify(probe.model, probe.train)
    device = resolve_device(params["device"])
    splits = load_splits(fetch(probe.data), probe.data.val_fraction)
    unigram_nats = unigram_cross_entropy(splits[0], splits[1], probe.model.vocab_size)
    runs: list[dict] = []
    selected: dict[str, float | None] = {}
    for arm, table in params["arms"].items():
        shared = (params, splits, unigram_nats, device)
        tuning = []
        for learning_rate in table["learning_rates"]:
            tuning.append(run_one(arm, table, learning_rate, params["tuning_seed"], PHASE_TUNING, *shared))
            announce(len(runs) + len(tuning), planned, tuning[-1])
        runs += tuning
        best = best_trial(tuning)
        selected[arm] = None if best is None else best["learning_rate"]
        if best is None:
            print(f"{arm}: every tuning trial diverged; no confirmation run", file=sys.stderr, flush=True)
            continue
        for seed in params["confirmation_seeds"]:
            runs.append(run_one(arm, table, best["learning_rate"], seed, PHASE_CONFIRMATION, *shared))
            announce(len(runs), planned, runs[-1])
    metrics = {
        "self_checks": sorted(checks),
        "unigram_baseline_nats": unigram_nats,
        "selected_learning_rates": selected,
        "arm_runs": runs,
    }
    Path(output_path).write_text(json.dumps(metrics, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
