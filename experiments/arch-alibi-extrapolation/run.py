"""Train the ALiBi variant, several seeds, and score it at the trained length and at 2x and 4x that length."""

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from alibi import AlibiGPT, verify

from llmlab.config import ModelConfig, parse_config
from llmlab.data.text import fetch, fixed_batches, load_splits
from llmlab.eval import NATS_TO_BITS
from llmlab.models.gpt import GPT, count_parameters
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import train

ARMS = {"learned": GPT, "alibi": AlibiGPT}
EVAL_AGREEMENT_NATS = 1e-3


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


def run_one(arm: str, seed: int, params: dict, splits: tuple, device: torch.device) -> dict:
    table = {
        "experiment": "arch-alibi-extrapolation",
        "kind": "train",
        "tier": 0,
        "device": params["device"],
        "tokenizer": "byte",
        "model": params["model"],
        "data": params["data"],
        "train": params["train"] | {"seed": seed},
    }
    cfg = parse_config(table)
    release_accelerator_memory(device)
    seed_everything(seed)
    model = ARMS[arm](cfg.model).to(device)
    outcome = train(model, splits[0], splits[1], cfg.model, cfg.train, device, time.monotonic)
    context, batch, batches = cfg.model.context_length, cfg.train.batch_size, cfg.train.eval_batches
    trained = per_position_loss(model, splits[1], batches, batch, context, device)
    assert abs(trained.mean().item() - outcome.final_val_loss) < EVAL_AGREEMENT_NATS, (
        "per-position evaluation must average to the training loop's validation loss"
    )
    longer = {}
    for factor in params["length_factors"] if arm != "learned" else []:
        losses = per_position_loss(model, splits[1], batches, batch // factor, factor * context, device)
        longer[str(factor)] = {
            "all_positions_nats": losses.mean().item(),
            "seen_positions_nats": losses[:context].mean().item(),
            "unseen_positions_nats": losses[context:].mean().item(),
        }
    return {
        "arm": arm,
        "seed": seed,
        "parameters": count_parameters(model),
        "val_loss_nats": outcome.final_val_loss,
        "val_bits_per_byte": outcome.final_val_loss * NATS_TO_BITS,
        "trained_length_second_half_nats": trained[context // 2 :].mean().item(),
        "longer_windows": longer,
        "wall_seconds": round(outcome.wall_seconds, 3),
        "steady_tokens_per_second": round(outcome.steady_steps * batch * context / outcome.steady_seconds, 1),
        "history": [[point.step, point.val_loss] for point in outcome.history],
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    checks = verify(ModelConfig(**(params["model"] | {"context_length": 32, "n_layers": 2})))
    device = resolve_device(params["device"])
    probe = parse_config(
        {
            "experiment": "arch-alibi-extrapolation",
            "kind": "train",
            "tier": 0,
            "device": params["device"],
            "tokenizer": "byte",
            "model": params["model"],
            "data": params["data"],
            "train": params["train"] | {"seed": request["seed"]},
        }
    )
    splits = load_splits(fetch(probe.data), probe.data.val_fraction)
    runs = [run_one(arm, seed, params, splits, device) for arm in params["arms"] for seed in params["seeds"]]
    Path(output_path).write_text(json.dumps({"self_checks": checks, "arm_runs": runs}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
