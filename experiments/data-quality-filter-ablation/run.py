"""Score two noise filters against ground-truth labels on CPU, then train five arms on equal bytes.

The language-model arms are cut from the `lm` part of the pool, which is also the part the filters are scored
on; the classifier is trained on the `classifier_train` part only. Arms: `clean` keeps the documents
labelled clean, `noisy` keeps all, `heuristic` and `classifier` keep what their filter does not flag,
`random` keeps a uniform sample of `noisy` with as many documents as the smaller filtered pool. Each arm's
training stream is its documents in a seeded shuffled order, each followed by the separator.
"""

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import filters
import noise
import numpy as np
import pool
import recovery
import torch

from llmlab.config import RunConfig, parse_config, planned_tokens
from llmlab.data.text import fetch
from llmlab.models.gpt import GPT, count_parameters
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.train import build_optimizer, train

EXPERIMENT = "data-quality-filter-ablation"
ARMS = ("clean", "noisy", "heuristic", "classifier", "random")
ARM_STREAM = 10
RANDOM_STREAM = 20
DEVELOPMENT_STREAM = 30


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


def timed(work: Callable[[], object]) -> tuple[object, float]:
    started = time.perf_counter()
    result = work()
    return result, time.perf_counter() - started


def as_tokens(data: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).long()


def filter_report(part: pool.Part, flagged: np.ndarray, seconds: float) -> dict:
    kinds = np.array(part.kinds)
    return filters.scores(part.is_noise, flagged) | {
        "flagged_share_by_kind": {
            kind: float(flagged[kinds == kind].mean()) for kind in (pool.CLEAN, *noise.NOISE_TYPES)
        },
        "retained_document_share": float((~flagged).mean()),
        "retained_byte_share": pool.composition(part, ~flagged)["bytes"] / pool.stored_bytes(part.documents),
        "seconds": seconds,
        "documents_per_second": len(part.documents) / seconds,
        "megabytes_per_second": pool.stored_bytes(part.documents) / 1e6 / seconds,
    }


def train_classifier(part: pool.Part, params: dict, seed: int) -> tuple[np.ndarray, dict]:
    """Parameters fitted on every document of `part`, at the penalty chosen on a development share of it."""
    started = time.perf_counter()
    features = filters.feature_matrix(part.documents, params["buckets"])
    rng = np.random.default_rng([seed, DEVELOPMENT_STREAM])
    penalty, trials = filters.select_penalty(features, part.is_noise, params, rng)
    parameters, fit = filters.fit_logistic(features, part.is_noise, penalty, params["max_iterations"])
    flagged = filters.logits(features, parameters) >= filters.decision_logit(params)
    record = {
        "l2_penalty": penalty,
        "trials": trials,
        "fit": fit,
        "scores_on_its_own_training_part": filters.scores(part.is_noise, flagged),
        "seconds": time.perf_counter() - started,
    }
    return parameters, record


def arm_selections(flags: dict[str, np.ndarray], is_noise: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    kept = {name: ~flagged for name, flagged in flags.items()}
    size = min(int(kept["heuristic"].sum()), int(kept["classifier"].sum()))
    sample = np.zeros(is_noise.size, dtype=bool)
    sample[np.random.default_rng([seed, RANDOM_STREAM]).choice(is_noise.size, size=size, replace=False)] = (
        True
    )
    selections = {
        "clean": ~is_noise,
        "noisy": np.ones(is_noise.size, dtype=bool),
        "heuristic": kept["heuristic"],
        "classifier": kept["classifier"],
        "random": sample,
    }
    assert tuple(selections) == ARMS, "the arms must be built in their declared order"
    return selections


def arm_stream(part: pool.Part, kept: np.ndarray, seed: int, arm: str) -> bytes:
    order = np.random.default_rng([seed, ARM_STREAM + ARMS.index(arm)]).permutation(np.flatnonzero(kept))
    return pool.joined([part.documents[index] for index in order.tolist()])


def check_budget(arms: dict[str, dict], budget: int, params: dict) -> None:
    for arm, summary in arms.items():
        if summary["passes_over_pool"] > params["pool_passes_max"]:
            raise pool.PoolError(
                f"arm {arm}: {budget} training bytes are {summary['passes_over_pool']:.2f} passes over its "
                f"{summary['bytes']} bytes, above pool.pool_passes_max {params['pool_passes_max']}"
            )
    noisy_bytes = 1.0 - arms["noisy"]["byte_share"][pool.CLEAN]
    if abs(noisy_bytes - params["noise_share"]) > params["noise_byte_share_tolerance"]:
        raise pool.PoolError(
            f"noise holds {noisy_bytes:.3f} of the pool's bytes, further than "
            f"{params['noise_byte_share_tolerance']} from its share of documents {params['noise_share']}"
        )


def run_one(
    arm: str, seed: int, params: dict, tokens: torch.Tensor, validation: torch.Tensor, device: torch.device
) -> dict:
    cfg = run_config(params, seed)
    release_accelerator_memory(device)
    seed_everything(seed)
    model = GPT(cfg.model).to(device)
    outcome = train(model, tokens, validation, cfg.model, cfg.train, device, time.monotonic, build_optimizer)
    assert outcome.tokens_seen == planned_tokens(cfg.model, cfg.train), "a run must consume its whole budget"
    steady = outcome.steady_steps * cfg.train.batch_size * cfg.model.context_length
    return {
        "arm": arm,
        "seed": seed,
        "parameters": count_parameters(model),
        "training_bytes": outcome.tokens_seen,
        "val_loss_nats": outcome.final_val_loss,
        "history_val_loss_nats": [point.val_loss for point in outcome.history],
        "last_train_loss_nats": outcome.last_train_loss,
        "wall_seconds": outcome.wall_seconds,
        "steady_bytes_per_second": round(steady / outcome.steady_seconds, 1),
    }


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params, seed = request["params"], request["seed"]
    started = time.perf_counter()
    checks = [
        *noise.verify(params["noise"]),
        *filters.verify(params["classifier"]),
        *recovery.verify(params["recovery"]),
    ]
    device = resolve_device(params["device"])
    probe = run_config(params, params["seeds"][0])
    budgets = {
        planned_tokens(cfg.model, cfg.train) for cfg in (run_config(params, s) for s in params["seeds"])
    }
    assert len(budgets) == 1, "every arm and seed must train on the same number of bytes"
    budget = budgets.pop()
    assert len(params["seeds"]) >= 3, "every arm needs at least 3 seeds"

    eligible = pool.eligible_documents(fetch(probe.data).read_bytes(), params["pool"])
    roles = pool.assign_roles(len(eligible), params["pool"], seed)
    parts = {
        name: pool.build_part(name, eligible, roles, params["pool"], params["noise"], seed)
        for name in pool.PARTS
    }
    checks += pool.verify(parts, roles, eligible, params["pool"])
    lm = parts["lm"]
    kinds = np.array(lm.kinds)

    heuristic = params["heuristic"]
    table, table_seconds = timed(
        lambda: filters.statistics_table(lm.documents, heuristic["short_line_bytes"])
    )
    assert np.all(table[kinds == "repeated_lines", 0] == 1.0 - 1.0 / params["noise"]["repeat_factor"]), (
        "every repeated-line document of the pool must have a duplicate-line share of 1 - 1/repeat_factor"
    )
    checks.append("pool: every repeated-line document has a duplicate-line share of 1 - 1/repeat_factor")
    flagged_heuristic, flag_seconds = timed(lambda: filters.heuristic_flags(table, heuristic))
    parameters, classifier_training = train_classifier(parts["classifier_train"], params["classifier"], seed)
    flagged_classifier, classifier_seconds = timed(
        lambda: filters.classifier_flags(lm.documents, parameters, params["classifier"])
    )
    flags = {"heuristic": flagged_heuristic, "classifier": flagged_classifier}
    heuristic_seconds = table_seconds + flag_seconds
    filter_reports = {
        "heuristic": filter_report(lm, flagged_heuristic, heuristic_seconds),
        "classifier": filter_report(lm, flagged_classifier, classifier_seconds),
        "union": filter_report(
            lm, flagged_heuristic | flagged_classifier, heuristic_seconds + classifier_seconds
        ),
    }

    selections = arm_selections(flags, lm.is_noise, seed)
    arms = {arm: pool.composition(lm, kept) for arm, kept in selections.items()}
    for summary in arms.values():
        summary["passes_over_pool"] = budget / summary["bytes"]
    check_budget(arms, budget, params["pool"])
    checks.append(
        "budget: every arm and seed trains on the same bytes, under the bound on passes over its pool"
    )

    validation = as_tokens(pool.joined([eligible[index] for index in roles["validation"].tolist()]))
    assert validation.numel() > probe.train.eval_regions * probe.train.eval_region_tokens, (
        "the validation text must hold the evaluation regions without overlap"
    )
    cpu_seconds = time.perf_counter() - started

    runs = []
    for arm in ARMS:
        tokens = as_tokens(arm_stream(lm, selections[arm], seed, arm))
        assert tokens.numel() == arms[arm]["bytes"], "an arm's stream must hold its documents and separators"
        runs += [run_one(arm, run_seed, params, tokens, validation, device) for run_seed in params["seeds"]]
    assert {run["training_bytes"] for run in runs} == {budget}, "every run must train on the same bytes"
    losses = {arm: [run["val_loss_nats"] for run in runs if run["arm"] == arm] for arm in ARMS}

    metrics = {
        "self_checks": checks,
        "pool": {
            "eligible_documents": len(eligible),
            "documents": {name: len(part.documents) for name, part in parts.items()},
            "validation_documents": int(roles["validation"].size),
            "validation_bytes": validation.numel(),
        },
        "filters": filter_reports,
        "classifier_training": classifier_training,
        "budget_bytes": budget,
        "arms": arms,
        "cpu_seconds_before_training": cpu_seconds,
        "arm_runs": runs,
        "recovery": recovery.summarise(losses, params["recovery"]),
    }
    Path(output_path).write_text(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
