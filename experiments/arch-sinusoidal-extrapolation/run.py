"""Train the sinusoidal-position variant at two table scales; score it at 1x, 2x and 4x the trained length."""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from sinusoidal import SinusoidalGPT, verify

from llmlab.config import ModelConfig, RunConfig, parse_config
from llmlab.data.text import fetch, fixed_batches, load_splits
from llmlab.eval import NATS_TO_BITS
from llmlab.models.gpt import count_parameters
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import build_optimizer, train

EXPERIMENT = "arch-sinusoidal-extrapolation"
EVAL_AGREEMENT_NATS = 1e-3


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


def per_position_loss(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    batches: int,
    batch_size: int,
    length: int,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    total = torch.zeros(length, dtype=torch.float64)
    with torch.no_grad():
        for inputs, targets in fixed_batches(tokens, batches, batch_size, length):
            logits, _ = model(inputs.to(device), None)
            losses = F.cross_entropy(logits.transpose(1, 2), targets.to(device), reduction="none")
            total += losses.mean(dim=0).cpu().double()
    return total / batches


def run_one(arm: str, scale: float, seed: int, params: dict, splits: tuple, device: torch.device) -> dict:
    cfg = run_config(params, seed)
    release_accelerator_memory(device)
    seed_everything(seed)
    model = SinusoidalGPT(cfg.model, scale).to(device)
    outcome = train(
        model, splits[0], splits[1], cfg.model, cfg.train, device, time.monotonic, build_optimizer
    )
    context, batch = cfg.model.context_length, cfg.train.batch_size
    batches = cfg.train.eval_regions // batch
    trained = per_position_loss(model, splits[1], batches, batch, context, device)
    assert abs(trained.mean().item() - outcome.final_val_loss) < EVAL_AGREEMENT_NATS, (
        "per-position evaluation must average to the training loop's validation loss"
    )
    longer = {}
    for factor in params["length_factors"]:
        losses = per_position_loss(model, splits[1], batches, batch // factor, factor * context, device)
        longer[str(factor)] = {
            "all_positions_nats": losses.mean().item(),
            "seen_positions_nats": losses[:context].mean().item(),
            "unseen_positions_nats": losses[context:].mean().item(),
        }
    return {
        "arm": arm,
        "scale": scale,
        "seed": seed,
        "parameters": count_parameters(model),
        "val_loss_nats": outcome.final_val_loss,
        "val_bits_per_byte": outcome.final_val_loss * NATS_TO_BITS,
        "steady_tokens_per_second": round(outcome.steady_steps * batch * context / outcome.steady_seconds, 1),
        "longer_windows": longer,
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    small = ModelConfig(**(params["model"] | {"context_length": 32, "n_layers": 2}))
    checks = [name for scale in params["scales"].values() for name in verify(small, scale)]
    device = resolve_device(params["device"])
    probe = run_config(params, request["seed"])
    assert probe.train.eval_region_tokens == probe.model.context_length, "regions are single windows here"
    assert probe.train.eval_regions % probe.train.batch_size == 0, "regions must fill whole batches"
    splits = load_splits(fetch(probe.data), probe.data.val_fraction)
    runs = [
        run_one(arm, scale, seed, params, splits, device)
        for arm, scale in params["scales"].items()
        for seed in params["seeds"]
    ]
    Path(output_path).write_text(json.dumps({"self_checks": sorted(set(checks)), "arm_runs": runs}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
