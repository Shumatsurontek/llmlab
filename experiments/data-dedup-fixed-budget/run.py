"""Inject labelled near-duplicates into real documents, deduplicate them, train three arms on equal bytes."""

import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import dedup
import numpy as np
import spans
import torch
from corpus import Corpus, CorpusError, build, joined, stored_bytes, substituted_word_counts
from corpus import verify as verify_substitution

from llmlab.config import RunConfig, parse_config, planned_tokens
from llmlab.data.minhash import band_matches, collision_probability, exact_jaccard, hash_coefficients
from llmlab.data.text import fetch
from llmlab.eval import evaluate
from llmlab.models.gpt import GPT, count_parameters
from llmlab.runtime import release_accelerator_memory, resolve_device, seed_everything
from llmlab.sample import generate
from llmlab.train import TrainingDiverged, build_optimizer, train

EXPERIMENT = "data-dedup-fixed-budget"
NUL_TOKEN = 0


@dataclass(frozen=True, kw_only=True)
class Arm:
    name: str
    documents: int
    cluster_documents: int
    tokens: torch.Tensor
    index: spans.SpanIndex
    in_cluster: np.ndarray


@dataclass(frozen=True, kw_only=True)
class Probes:
    """Text every arm is scored on: held-out documents, source originals, training documents seen by all."""

    heldout: torch.Tensor
    sources: torch.Tensor
    control: torch.Tensor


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


def tokens_of(documents: tuple[bytes, ...] | list[bytes]) -> torch.Tensor:
    return torch.frombuffer(bytearray(joined(documents)), dtype=torch.uint8).long()


def deduplicate(built: Corpus, minhash: dict, seed: int) -> tuple[dict, dict, list[np.ndarray], np.ndarray]:
    """Roots and timed report of each method, with the shingles and signatures of the training documents."""
    started = time.perf_counter()
    roots = {"exact": dedup.exact_roots(built.documents)}
    report = {"exact": {"seconds": time.perf_counter() - started}}
    started = time.perf_counter()
    multipliers, offsets = hash_coefficients(minhash["num_hashes"], seed)
    shingles = [dedup.shingle_ids(document, minhash["shingle_words"]) for document in built.documents]
    signed = dedup.sign(shingles, multipliers, offsets)
    signature_seconds = time.perf_counter() - started
    for shape, (bands, rows) in minhash["band_shapes"].items():
        started = time.perf_counter()
        roots[shape] = dedup.transitive_roots(signed, bands, rows)
        clustering_seconds = time.perf_counter() - started
        outside = dedup.outside_label_jaccards(roots[shape], built.group, shingles)
        report[shape] = {
            "bands": bands,
            "rows": rows,
            "signature_seconds": signature_seconds,
            "clustering_seconds": clustering_seconds,
            "seconds": signature_seconds + clustering_seconds,
            "outside_label_jaccard_min": outside[0] if outside else None,
            "outside_label_jaccard_median": statistics.median(outside) if outside else None,
        }
    for method, method_roots in roots.items():
        report[method] |= dedup.score(method_roots, built.group)
    return roots, report, shingles, signed


def hold_out(built: Corpus, signed: np.ndarray, minhash: dict, seed: int) -> tuple[list[bytes], dict, str]:
    """Held-out candidates that neither equal a training document nor share a band with one, at any shape."""
    multipliers, offsets = hash_coefficients(minhash["num_hashes"], seed)
    shapes = minhash["band_shapes"]
    training = set(built.documents)
    taken = {
        (shape, key)
        for shape, (bands, rows) in shapes.items()
        for row in signed
        for key in dedup.band_keys(row, bands, rows)
    }
    kept, kept_signatures, identical, near = [], [], 0, 0
    for document in built.heldout_candidates:
        signature = dedup.sign([dedup.shingle_ids(document, minhash["shingle_words"])], multipliers, offsets)[
            0
        ]
        keys = {(shape, key) for shape, (b, r) in shapes.items() for key in dedup.band_keys(signature, b, r)}
        if document in training:
            identical += 1
        elif keys & taken:
            near += 1
        else:
            kept.append(document)
            kept_signatures.append(signature)
    assert not set(kept) & training, "no held-out document may be a training document, source or copy"
    for signature in kept_signatures:
        for shape, (bands, rows) in shapes.items():
            assert not band_matches(np.broadcast_to(signature, signed.shape), signed, bands, rows).any(), (
                f"{shape}: a held-out document shares a band with a training document"
            )
    counts = {
        "heldout_documents": len(kept),
        "heldout_bytes": stored_bytes(kept),
        "heldout_dropped_identical": identical,
        "heldout_dropped_near_duplicate": near,
    }
    return kept, counts, "heldout_shares_no_document_and_no_band_with_training"


def check_corpus(
    built: Corpus, params: dict, shingles: list[np.ndarray], exact_removed: int
) -> tuple[dict, list[str]]:
    """Recount the injection from the documents and their labels; every tolerance is in `params.checks`."""
    settings, checks = params["corpus"], params["checks"]
    sizes = np.array([len(document) + 1 for document in built.documents])
    share = int(sizes[built.is_copy].sum()) / int(sizes.sum())
    assert abs(share - settings["duplicate_share"]) <= checks["duplicate_share_tolerance"], (
        f"copies are {share:.4f} of the training bytes, not {settings['duplicate_share']} within "
        f"{checks['duplicate_share_tolerance']}"
    )
    members = np.bincount(built.group[built.group >= 0])
    originals = np.flatnonzero((built.group >= 0) & ~built.is_copy)
    assert members.size == originals.size == len(built.sources), "one cluster and one original per source"
    assert (members == settings["copies_per_source"] + 1).all(), "every source must have the stated copies"
    original_of = {int(built.group[index]): index for index in originals.tolist()}
    differing = compared = 0
    jaccards = []
    for index in np.flatnonzero(built.is_copy).tolist():
        original = original_of[int(built.group[index])]
        assert built.documents[original] == built.sources[int(built.group[index])], "labels must name sources"
        changed, words = substituted_word_counts(built.documents[index], built.documents[original])
        differing += changed
        compared += words
        jaccards.append(exact_jaccard(shingles[index], shingles[original]))
    assert (differing, compared) == (built.words_substituted, built.words_copied), (
        "the words that differ between copies and sources must be the words the injection substituted"
    )
    rate = differing / compared
    assert abs(rate - settings["substitution_rate"]) <= checks["substitution_rate_tolerance"], (
        f"substitution rate {rate:.5f} is not {settings['substitution_rate']} within "
        f"{checks['substitution_rate_tolerance']}"
    )
    survive = (1.0 - settings["substitution_rate"]) ** params["minhash"]["shingle_words"]
    closed = survive / (2.0 - survive)
    measured = statistics.fmean(jaccards)
    assert abs(measured - closed) <= checks["copy_jaccard_tolerance"], (
        f"mean copy-to-source Jaccard {measured:.4f} is not the closed form {closed:.4f} within "
        f"{checks['copy_jaccard_tolerance']}"
    )
    identical = len(built.documents) - len(set(built.documents))
    assert exact_removed == identical, (
        f"exact hashing removed {exact_removed} documents, {identical} are byte-identical to an earlier one"
    )
    facts = {
        "training_documents": len(built.documents),
        "sources": len(built.sources),
        "copies": int(built.is_copy.sum()),
        "raw_bytes": int(sizes.sum()),
        "duplicate_share": share,
        "substitution_rate": rate,
        "copy_source_jaccard_mean": measured,
        "byte_identical_documents": identical,
    }
    names = [
        "duplicate_share_within_tolerance",
        "every_source_has_the_stated_copies",
        "substitution_rate_recounted_within_tolerance",
        "copy_source_jaccard_matches_closed_form",
        "exact_hash_removals_equal_byte_identical_documents",
    ]
    return facts, names


def closed_forms(params: dict) -> dict:
    survive = (1.0 - params["corpus"]["substitution_rate"]) ** params["minhash"]["shingle_words"]
    similarity = {"copy_source": survive / (2.0 - survive), "copy_copy": survive**2 / (2.0 - survive**2)}
    return {
        "jaccard": similarity,
        "collision_probability": {
            shape: {pair: collision_probability(s, bands, rows) for pair, s in similarity.items()}
            for shape, (bands, rows) in params["minhash"]["band_shapes"].items()
        },
    }


def make_arm(name: str, built: Corpus, kept: np.ndarray, anchor_bytes: int) -> Arm:
    documents = [document for document, keep in zip(built.documents, kept.tolist(), strict=True) if keep]
    text = np.frombuffer(joined(documents), dtype=np.uint8)
    sizes = np.array([len(document) + 1 for document in documents])
    in_cluster = built.group[kept] >= 0
    return Arm(
        name=name,
        documents=len(documents),
        cluster_documents=int(in_cluster.sum()),
        tokens=torch.from_numpy(text.astype(np.int64)),
        index=spans.build_index(text, anchor_bytes),
        in_cluster=np.repeat(in_cluster, sizes),
    )


def control_documents(built: Corpus, roots: dict, count: int) -> list[bytes]:
    """The first `count` training documents outside every cluster that every method keeps."""
    position = np.arange(len(built.documents))
    everywhere = built.group < 0
    for method_roots in roots.values():
        everywhere &= method_roots == position
    chosen = np.flatnonzero(everywhere)[:count]
    if chosen.size < count:
        raise CorpusError(f"only {chosen.size} documents are kept by every method, {count} needed")
    return [built.documents[index] for index in chosen.tolist()]


def check_budget(
    arms: dict[str, Arm], probes: Probes, params: dict, cfg: RunConfig
) -> tuple[dict, list[str]]:
    budget = planned_tokens(cfg.model, cfg.train)
    exposures = (params["corpus"]["copies_per_source"] + 1) * budget / arms["raw"].tokens.numel()
    if exposures < params["cluster_exposures_min"]:
        raise CorpusError(
            f"a cluster is seen {exposures:.1f} times in the raw arm, below cluster_exposures_min "
            f"{params['cluster_exposures_min']}: the budget cannot show an effect of duplication"
        )
    scored = {
        "heldout": cfg.train.eval_regions * cfg.train.eval_region_tokens,
        "sources": params["memorisation"]["eval_regions"] * cfg.train.eval_region_tokens,
        "control": params["memorisation"]["eval_regions"] * cfg.train.eval_region_tokens,
    }
    for name, needed in scored.items():
        available = getattr(probes, name).numel()
        if available <= needed:
            raise CorpusError(f"{name}: {available} bytes cannot hold {needed} bytes of separate regions")
    for arm in arms.values():
        assert arm.tokens.numel() > cfg.model.context_length + 1, f"{arm.name}: shorter than one window"
    for run_seed in params["seeds"]:
        seeded = run_config(params, run_seed)
        assert planned_tokens(seeded.model, seeded.train) == budget, "every run must plan the same bytes"
    facts = {"budget_bytes_per_run": budget, "cluster_exposures_raw": exposures}
    return facts, ["every_arm_trains_on_the_same_planned_bytes", "clusters_seen_often_enough_in_raw_arm"]


def run_one(arm: Arm, seed: int, params: dict, probes: Probes, device: torch.device) -> dict:
    cfg = run_config(params, seed)
    memo = params["memorisation"]
    release_accelerator_memory(device)
    seed_everything(seed)
    model = GPT(cfg.model).to(device)
    record = {"arm": arm.name, "seed": seed, "parameters": count_parameters(model), "diverged": False}
    try:
        outcome = train(
            model, arm.tokens, probes.heldout, cfg.model, cfg.train, device, time.monotonic, build_optimizer
        )
    except TrainingDiverged as error:
        return record | {"diverged": True, "divergence": str(error)}
    assert outcome.tokens_seen == planned_tokens(cfg.model, cfg.train), (
        "an arm must train on the planned bytes"
    )
    context, batch, region = cfg.model.context_length, cfg.train.batch_size, cfg.train.eval_region_tokens
    started = time.monotonic()
    prompt = torch.full((memo["samples"], 1), NUL_TOKEN, dtype=torch.long, device=device)
    generator = torch.Generator().manual_seed(seed)
    drawn = generate(model, prompt, memo["new_bytes"], context, memo["temperature"], memo["top_k"], generator)
    samples = drawn[:, 1:].cpu().numpy().astype(np.uint8)
    sample_seconds = time.monotonic() - started
    return record | {
        "val_loss_nats": outcome.final_val_loss,
        "history_val_loss_nats": [point.val_loss for point in outcome.history],
        "source_loss_nats": evaluate(
            model, probes.sources, memo["eval_regions"], region, context, batch, device
        ),
        "control_loss_nats": evaluate(
            model, probes.control, memo["eval_regions"], region, context, batch, device
        ),
        "tokens_seen": outcome.tokens_seen,
        "steady_bytes_per_second": round(outcome.steady_steps * batch * context / outcome.steady_seconds, 1),
        "train_seconds": outcome.wall_seconds,
        "sample_seconds": sample_seconds,
        "samples": spans.summarize(samples, arm.index, arm.in_cluster, memo["span_bytes"]),
    }


def heldout_windows(heldout: torch.Tensor, count: int, size: int) -> np.ndarray:
    """`count` evenly spaced windows of held-out text, the size of a sample: what unmemorised text scores."""
    starts = torch.linspace(0, heldout.numel() - size, count).long()
    return heldout[starts.unsqueeze(1) + torch.arange(size).unsqueeze(0)].numpy().astype(np.uint8)


def main(input_path: str, output_path: str) -> int:
    request = json.loads(Path(input_path).read_text())
    params, seed = request["params"], request["seed"]
    memo = params["memorisation"]
    started = time.perf_counter()
    checks = verify_substitution(seed)
    checks += dedup.verify(params["minhash"], params["checks"], seed)
    checks += spans.verify(memo["anchor_bytes"], seed)
    cfg = run_config(params, seed)
    built = build(fetch(cfg.data).read_bytes(), params["corpus"], seed)
    roots, dedup_report, shingles, signed = deduplicate(built, params["minhash"], seed)
    corpus_facts, names = check_corpus(built, params, shingles, dedup_report["exact"]["removed"])
    checks += names
    heldout, heldout_facts, name = hold_out(built, signed, params["minhash"], seed)
    checks.append(name)
    position = np.arange(len(built.documents))
    kept = {
        "raw": np.ones(position.size, dtype=bool),
        "exact": roots["exact"] == position,
        "minhash": roots[params["training_band_shape"]] == position,
    }
    arms = {name: make_arm(name, built, mask, memo["anchor_bytes"]) for name, mask in kept.items()}
    probes = Probes(
        heldout=tokens_of(heldout),
        sources=tokens_of(built.sources),
        control=tokens_of(control_documents(built, roots, len(built.sources))),
    )
    budget_facts, names = check_budget(arms, probes, params, cfg)
    checks += names
    reference = heldout_windows(probes.heldout, memo["samples"], memo["new_bytes"])
    arm_facts = {
        arm.name: {
            "documents": arm.documents,
            "cluster_documents": arm.cluster_documents,
            "bytes": arm.tokens.numel(),
            "times_read": budget_facts["budget_bytes_per_run"] / arm.tokens.numel(),
            "identical_to_raw": bool(torch.equal(arm.tokens, arms["raw"].tokens)),
            "heldout_text_reference": spans.summarize(
                reference, arm.index, arm.in_cluster, memo["span_bytes"]
            ),
        }
        for arm in arms.values()
    }
    cpu_seconds = time.perf_counter() - started
    device = resolve_device(params["device"])
    runs = [
        run_one(arm, run_seed, params, probes, device)
        for run_seed in params["seeds"]
        for arm in arms.values()
    ]
    metrics = {
        "self_checks": checks,
        "corpus": corpus_facts | heldout_facts | budget_facts,
        "closed_forms": closed_forms(params),
        "dedup": dedup_report,
        "arms": arm_facts,
        "cpu_seconds_before_training": cpu_seconds,
        "arm_runs": runs,
    }
    Path(output_path).write_text(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
