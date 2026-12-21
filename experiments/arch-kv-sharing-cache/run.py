"""Train an 8-head GPT with full, grouped, single and latent key-value heads; count what each must cache."""

import copy
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from kv_sharing import (
    build_arm,
    cache_elements_per_token_per_layer,
    cacheable,
    cached_logits,
    model_parameters,
    sharpened,
    verify,
)

from llmlab.config import ModelConfig, RunConfig, parse_config
from llmlab.data.text import fetch, load_splits
from llmlab.eval import NATS_TO_BITS
from llmlab.models.gpt import GPT, count_parameters
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import build_optimizer, train

EXPERIMENT = "arch-kv-sharing-cache"
PARAM_KEYS = {"device", "seeds", "decode", "arms", "model", "data", "train"}
DECODE_KEYS = {"device", "timed_passes"}
DECODE_DEVICE = "cpu"
RUNS_MAX = 12
TIMED_PASSES_MAX = 8
CHECK_CONTEXT = 32
CHECK_LAYERS = 2
PREFLIGHT_BATCH = 2
PREFLIGHT_STEPS = 16
PREFLIGHT_SEED = 0
DECODE_AGREEMENT_LOGITS = 1e-3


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


def preflight(arms: dict[str, dict], cfg: ModelConfig, device: torch.device) -> list[str]:
    """One forward and backward pass of every arm on the training device, before any run is paid for."""
    passed = []
    for name, spec in arms.items():
        seed_everything(PREFLIGHT_SEED)
        model = sharpened(build_arm(cfg, spec)).to(device)
        tokens = torch.randint(0, cfg.vocab_size, (PREFLIGHT_BATCH, PREFLIGHT_STEPS + 1)).to(device)
        _, loss = model(tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous())
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        assert all(gradient is not None for gradient in gradients), f"{name}: a weight received no gradient"
        assert all(bool(torch.isfinite(gradient).all()) for gradient in gradients), (
            f"{name}: non-finite gradient on {device.type}"
        )
        passed.append(name)
    return passed


def decode_measurement(model: GPT, window: torch.Tensor, timed_passes: int) -> dict:
    """Decode one window byte by byte from a real cache, on DECODE_DEVICE, and time it.

    The first pass is not timed: it is compared with the full forward pass of the same trained weights.
    """
    reference = copy.deepcopy(model).to(DECODE_DEVICE).eval()
    decoder = cacheable(reference)
    with torch.no_grad():
        full, _ = reference(window, None)
    stepwise, stored_elements = cached_logits(decoder, window)
    gap = (stepwise - full).abs().max().item()
    assert gap < DECODE_AGREEMENT_LOGITS, f"cached decoding is {gap} logits away from the full forward pass"
    seconds_per_byte = []
    for _ in range(timed_passes):
        started = time.perf_counter()
        cached_logits(decoder, window)
        seconds_per_byte.append((time.perf_counter() - started) / window.size(1))
    return {
        "cache_elements_per_token_per_layer": stored_elements,
        "decode_max_logit_gap": gap,
        "decode_seconds_per_byte_passes": seconds_per_byte,
        "decode_seconds_per_byte": min(seconds_per_byte),
        "decode_seconds_per_byte_median": statistics.median(seconds_per_byte),
    }


def run_one(arm: str, spec: dict, seed: int, params: dict, splits: tuple, device: torch.device) -> dict:
    cfg = run_config(params, seed)
    release_accelerator_memory(device)
    seed_everything(seed)
    model = build_arm(cfg.model, spec).to(device)
    parameters = count_parameters(model)
    assert parameters == model_parameters(cfg.model, spec), f"{arm}: parameter count is not the closed form"
    outcome = train(
        model, splits[0], splits[1], cfg.model, cfg.train, device, time.monotonic, build_optimizer
    )
    window = splits[1][: cfg.model.context_length].unsqueeze(0)
    decode = decode_measurement(model, window, params["decode"]["timed_passes"])
    assert decode["cache_elements_per_token_per_layer"] == cache_elements_per_token_per_layer(
        cfg.model, spec
    ), f"{arm}: the decode stores are not the size of the closed form"
    assert outcome.steady_steps > 0, "max_steps is too small to leave a step after the throughput warm-up"
    steady_bytes = outcome.steady_steps * cfg.train.batch_size * cfg.model.context_length
    return {
        "arm": arm,
        "seed": seed,
        "parameters": parameters,
        "val_loss_nats": outcome.final_val_loss,
        "val_bits_per_byte": outcome.final_val_loss * NATS_TO_BITS,
        "val_loss_nats_by_step": {str(point.step): point.val_loss for point in outcome.history},
        "steady_tokens_per_second": round(steady_bytes / outcome.steady_seconds, 1),
        "train_seconds": round(outcome.train_seconds, 2),
        "wall_seconds": round(outcome.wall_seconds, 2),
        **decode,
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    assert set(params) == PARAM_KEYS, f"params must have exactly the keys {sorted(PARAM_KEYS)}"
    assert set(params["decode"]) == DECODE_KEYS, f"params.decode must have exactly {sorted(DECODE_KEYS)}"
    assert params["decode"]["device"] == DECODE_DEVICE, f"decoding is timed on {DECODE_DEVICE!r} only"
    assert 1 <= params["decode"]["timed_passes"] <= TIMED_PASSES_MAX, "timed_passes outside its bound"
    arms, seeds = params["arms"], params["seeds"]
    assert 1 <= len(arms) * len(seeds) <= RUNS_MAX, f"{len(arms)} arms x {len(seeds)} seeds exceed {RUNS_MAX}"
    small = ModelConfig(**(params["model"] | {"context_length": CHECK_CONTEXT, "n_layers": CHECK_LAYERS}))
    checks = verify(small, arms)
    device = resolve_device(params["device"])
    probe = run_config(params, request["seed"])
    preflighted = preflight(arms, probe.model, device)
    splits = load_splits(fetch(probe.data), probe.data.val_fraction)
    runs = [run_one(arm, spec, seed, params, splits, device) for seed in seeds for arm, spec in arms.items()]
    Path(output_path).write_text(
        json.dumps(
            {
                "self_checks": sorted(checks),
                "device_preflight_passed": preflighted,
                "decode_device": DECODE_DEVICE,
                "arm_runs": runs,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
