"""AdamW over warmup length x beta2 at the tuned peak rate and at three times it; divergence is recorded."""

import json
import sys
import time
from pathlib import Path

import torch

from llmlab.config import RunConfig, parse_config
from llmlab.data.text import fetch, load_splits
from llmlab.models.gpt import GPT
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import TrainingDiverged, build_optimizer, train

EXPERIMENT = "opt-warmup-beta2-schedule"
CELLS_MAX = 64


def run_config(params: dict, cell: dict, seed: int) -> RunConfig:
    overrides = {
        "learning_rate": cell["learning_rate"],
        "warmup_steps": cell["warmup_steps"],
        "beta2": cell["beta2"],
        "seed": seed,
    }
    return parse_config(
        {
            "experiment": EXPERIMENT,
            "kind": "train",
            "tier": 0,
            "device": params["device"],
            "tokenizer": "byte",
            "model": params["model"],
            "data": params["data"],
            "train": params["train"] | overrides,
        }
    )


def run_one(cell: dict, seed: int, params: dict, splits: tuple, device: torch.device) -> dict:
    cfg = run_config(params, cell, seed)
    release_accelerator_memory(device)
    seed_everything(seed)
    model = GPT(cfg.model).to(device)
    record = cell | {"seed": seed, "diverged": False, "val_loss_nats": None, "history_val_loss_nats": []}
    try:
        outcome = train(
            model, splits[0], splits[1], cfg.model, cfg.train, device, time.monotonic, build_optimizer
        )
    except TrainingDiverged as error:
        return record | {"diverged": True, "divergence": str(error)}
    print(f"{cell} seed {seed}: {outcome.final_val_loss:.4f} in {outcome.wall_seconds:.0f}s", file=sys.stderr)
    return record | {
        "val_loss_nats": outcome.final_val_loss,
        "history_val_loss_nats": [point.val_loss for point in outcome.history],
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    rates = ((params["tuned_rate"], params["tuned_warmups"]), (params["high_rate"], params["high_warmups"]))
    cells = [
        {"learning_rate": rate, "warmup_steps": warmup, "beta2": beta2}
        for rate, warmups in rates
        for warmup in warmups
        for beta2 in params["beta2s"]
    ]
    assert 1 <= len(cells) * len(params["seeds"]) <= CELLS_MAX, "the sweep exceeds its bound on runs"
    device = resolve_device(params["device"])
    probe = run_config(params, cells[0], request["seed"])
    splits = load_splits(fetch(probe.data), probe.data.val_fraction)
    runs = [run_one(cell, seed, params, splits, device) for cell in cells for seed in params["seeds"]]
    Path(output_path).write_text(json.dumps({"cell_runs": runs}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
