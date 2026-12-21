"""Train one GPT per number tokenisation and seed on addition; score greedy exact match on held-out sums."""

import json
import sys
import time
from pathlib import Path

import torch
from addition import Buckets, answer_targets, held_out_buckets, lay_out, pair_keys, training_pairs
from loop import LoopConfig, train_answer_only
from numtok import SCHEMES
from scoring import ALL, score
from selfcheck import model_config, other_parameters, verify

from llmlab.models.gpt import GPT
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import TrainingDiverged

RUNS_MAX = 16


def run_one(
    arm: str, seed: int, params: dict, buckets: Buckets, held_out: torch.Tensor, device: torch.device
) -> dict:
    scheme = SCHEMES[arm]
    cfg = LoopConfig(**params["train"])
    model_cfg = model_config(params["model"], scheme)
    release_accelerator_memory(device)
    seed_everything(seed)
    model = GPT(model_cfg).to(device)
    generator = torch.Generator().manual_seed(seed)
    lengths = torch.tensor(params["operand_lengths"])
    redrawn = 0

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal redrawn
        a, b, replaced = training_pairs(cfg.batch_size, lengths, held_out, generator)
        assert not torch.isin(pair_keys(a, b), held_out).any(), "a held-out pair reached a training batch"
        redrawn += replaced
        sequences = lay_out(a, b, scheme)
        return sequences, answer_targets(sequences, scheme)

    probe_buckets = {
        name: (a[: params["probe_per_bucket"]], b[: params["probe_per_bucket"]])
        for name, (a, b) in buckets.items()
    }

    def probe() -> dict:
        held = score(model, probe_buckets, scheme, model_cfg.context_length, device)["groups"][ALL]
        return {"probe_accuracy": held["accuracy"], "probe_answer_nats": held["answer_nats"]}

    sequence_tokens = lay_out(*next(iter(buckets.values())), scheme).size(1)
    assert sequence_tokens <= model_cfg.context_length, "an example must fit the context"
    record = {
        "arm": arm,
        "seed": seed,
        "vocab_size": scheme.vocab_size,
        "token_embedding_parameters": scheme.vocab_size * model_cfg.d_model,
        "other_parameters": other_parameters(model_cfg),
        "sequence_tokens": sequence_tokens,
        "diverged": False,
    }
    try:
        outcome = train_answer_only(model, next_batch, cfg, device, time.monotonic, probe)
    except TrainingDiverged as error:
        return record | {"diverged": True, "divergence": str(error)}
    scored = score(model, buckets, scheme, model_cfg.context_length, device)
    return record | outcome | scored | {"redrawn_training_pairs": redrawn}


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params = request["params"]
    assert 1 <= len(params["arms"]) * len(params["seeds"]) <= RUNS_MAX, "the sweep exceeds its bound on runs"
    assert params["probe_per_bucket"] <= params["test_per_bucket"], "the probe is a subset of the test set"
    checks = verify(params)
    device = resolve_device(params["device"])
    buckets = held_out_buckets(params["operand_lengths"], params["test_per_bucket"], params["test_seed"])
    held_out = torch.cat([pair_keys(a, b) for a, b in buckets.values()]).sort().values
    runs = [
        run_one(arm, seed, params, buckets, held_out, device)
        for arm in params["arms"]
        for seed in params["seeds"]
    ]
    Path(output_path).write_text(json.dumps({"self_checks": checks, "arm_runs": runs}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
