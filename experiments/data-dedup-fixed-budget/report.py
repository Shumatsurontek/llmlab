"""Print the deduplication table, each arm's losses and samples, and one verdict line per hypothesis."""

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RECALL_FLOOR = 0.95
PRECISION_FLOOR = 0.95
EXACT_RECALL_CEILING = 0.05
LOSS_THRESHOLD_NATS = 0.01
SOURCE_LOSS_THRESHOLD_NATS = 0.05
STANDARD_ERRORS = 3.0
BACKLOG_SPAN_BYTES = "200"
FLAGGED_RAW_SAMPLES_MIN = 10
FALL_FACTOR = 5.0
RUNS_PER_ARM_MIN = 2


def verdict(held: bool) -> str:
    return "held" if held else "failed"


def mean_of(runs: list[dict], key: str) -> float:
    return statistics.fmean(run[key] for run in runs)


def flagged(runs: list[dict], span: str, key: str) -> tuple[int, int]:
    return sum(run["samples"]["spans"][span][key] for run in runs), sum(
        run["samples"]["samples"] for run in runs
    )


def print_dedup(metrics: dict) -> None:
    corpus, dedup = metrics["corpus"], metrics["dedup"]
    print(
        f"corpus: {corpus['training_documents']} documents, {corpus['raw_bytes']:,} bytes, "
        f"{corpus['sources']} sources, {corpus['copies']} copies = {corpus['duplicate_share']:.4f} of bytes; "
        f"substitution rate {corpus['substitution_rate']:.4f}; "
        f"copy-to-source Jaccard {corpus['copy_source_jaccard_mean']:.3f}"
    )
    print(
        f"held out: {corpus['heldout_documents']} documents, {corpus['heldout_bytes']:,} bytes; dropped "
        f"{corpus['heldout_dropped_identical']} identical and {corpus['heldout_dropped_near_duplicate']} near"
    )
    for method, row in dedup.items():
        precision = "n/a" if row["precision"] is None else f"{row['precision']:.4f}"
        closed = metrics["closed_forms"]["collision_probability"].get(method)
        pair = f"; pair collision {closed['copy_source']:.3f} / {closed['copy_copy']:.3f}" if closed else ""
        print(
            f"{method:>10}: kept {row['kept']}, removed {row['removed']} ({row['removed_outside_labels']} "
            f"outside labels), recall {row['recall']:.4f}, precision {precision}, "
            f"{row['seconds']:.2f} s CPU{pair}"
        )
    exact, published, wide = dedup["exact"], dedup["published"], dedup["wide"]
    print(f"H1a exact recall {exact['recall']:.4f} < {EXACT_RECALL_CEILING}: ", end="")
    print(verdict(exact["recall"] < EXACT_RECALL_CEILING))
    print(
        f"H1b published recall {published['recall']:.4f} >= {RECALL_FLOOR} (predicted 0.35 to 0.50): ", end=""
    )
    print(verdict(published["recall"] >= RECALL_FLOOR))
    held = wide["recall"] >= RECALL_FLOOR and wide["precision"] >= PRECISION_FLOOR
    print(
        f"H1c wide recall {wide['recall']:.4f} >= {RECALL_FLOOR} and precision {wide['precision']:.4f} ",
        end="",
    )
    print(f">= {PRECISION_FLOOR}: {verdict(held)}")


def print_arms(metrics: dict, arms: dict[str, list[dict]]) -> None:
    for arm, runs in arms.items():
        facts = metrics["arms"][arm]
        losses = [run["val_loss_nats"] for run in runs]
        print(
            f"{arm:>8}: {facts['documents']} documents read {facts['times_read']:.2f} times; held-out "
            f"{', '.join(f'{loss:.4f}' for loss in losses)}; mean {statistics.fmean(losses):.4f}, stdev "
            f"{statistics.stdev(losses):.4f}; sources {mean_of(runs, 'source_loss_nats'):.4f}; control "
            f"{mean_of(runs, 'control_loss_nats'):.4f}; {mean_of(runs, 'steady_bytes_per_second'):,.0f} "
            f"bytes/s; train {mean_of(runs, 'train_seconds'):.1f} s, "
            f"sampling {mean_of(runs, 'sample_seconds'):.1f} s"
        )
        for span in runs[0]["samples"]["spans"]:
            with_span, samples = flagged(runs, span, "samples_with_span")
            in_cluster, _ = flagged(runs, span, "samples_with_span_in_cluster")
            covered, _ = flagged(runs, span, "covered_bytes")
            reference = facts["heldout_text_reference"]
            print(
                f"          spans >= {span} bytes: {with_span}/{samples} samples, {in_cluster} in a cluster, "
                f"{100 * covered / (samples * runs[0]['samples']['sample_bytes']):.3f} % of bytes; held-out "
                f"text {reference['spans'][span]['samples_with_span']}/{reference['samples']}"
            )


def print_loss_hypotheses(arms: dict[str, list[dict]]) -> None:
    means = {arm: mean_of(runs, "val_loss_nats") for arm, runs in arms.items()}
    variances = [statistics.variance(run["val_loss_nats"] for run in runs) for runs in arms.values()]
    seeds = min(len(runs) for runs in arms.values())
    pooled = math.sqrt(statistics.fmean(variances))
    resolved = STANDARD_ERRORS * pooled * math.sqrt(2.0 / seeds)
    print(
        f"pooled seed stdev {pooled:.4f} nats; {STANDARD_ERRORS:.0f} standard errors of a difference: "
        f"{resolved:.4f}"
    )
    gain = means["raw"] - means["minhash"]
    if gain >= max(LOSS_THRESHOLD_NATS, resolved):
        outcome = "held"
    else:
        outcome = "failed" if resolved <= LOSS_THRESHOLD_NATS else "undecided"
    print(
        f"H2 raw minus minhash {gain:+.4f} nats >= {LOSS_THRESHOLD_NATS}, resolved above {resolved:.4f}: "
        f"{outcome}"
    )
    control = abs(means["raw"] - means["exact"])
    print(
        f"H3 |raw minus exact| {control:.4f} nats < {LOSS_THRESHOLD_NATS}: "
        f"{verdict(control < LOSS_THRESHOLD_NATS)}"
    )
    sources = mean_of(arms["minhash"], "source_loss_nats") - mean_of(arms["raw"], "source_loss_nats")
    seen_by_all = mean_of(arms["minhash"], "control_loss_nats") - mean_of(arms["raw"], "control_loss_nats")
    print(
        f"H4 minhash minus raw on the sources {sources:+.4f} nats >= {SOURCE_LOSS_THRESHOLD_NATS} "
        f"(control documents {seen_by_all:+.4f}): {verdict(sources >= SOURCE_LOSS_THRESHOLD_NATS)}"
    )


def print_span_hypothesis(arms: dict[str, list[dict]]) -> None:
    raw, samples = flagged(arms["raw"], BACKLOG_SPAN_BYTES, "samples_with_span")
    minhash, minhash_samples = flagged(arms["minhash"], BACKLOG_SPAN_BYTES, "samples_with_span")
    if raw < FLAGGED_RAW_SAMPLES_MIN:
        outcome = f"undecided, fewer than {FLAGGED_RAW_SAMPLES_MIN} raw samples flagged"
    else:
        outcome = verdict(minhash / minhash_samples <= raw / samples / FALL_FACTOR)
    print(
        f"H5 samples with a {BACKLOG_SPAN_BYTES}-byte training span: raw {raw}/{samples}, minhash "
        f"{minhash}/{minhash_samples}, fall of {FALL_FACTOR:.0f}x required: {outcome}"
    )


def main() -> int:
    metrics = json.loads((Path(__file__).parent / "results.json").read_text())["runs"][0]["metrics"]
    print(f"self checks passed ({len(metrics['self_checks'])}):", ", ".join(metrics["self_checks"]))
    print_dedup(metrics)
    arms = defaultdict(list)
    for run in metrics["arm_runs"]:
        if run["diverged"]:
            print(f"diverged: {run['arm']} seed {run['seed']}: {run['divergence']}")
        else:
            arms[run["arm"]].append(run)
    if any(len(arms[arm]) < RUNS_PER_ARM_MIN for arm in metrics["arms"]):
        print(f"H2 to H5 cannot be read: an arm has fewer than {RUNS_PER_ARM_MIN} completed runs")
        return 0
    print_arms(metrics, arms)
    assert len({run["tokens_seen"] for runs in arms.values() for run in runs}) == 1, (
        "every completed run must have trained on the same number of bytes"
    )
    print_loss_hypotheses(arms)
    print_span_hypothesis(arms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
