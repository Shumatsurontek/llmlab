"""Print each hypothesis of the README against `results.json`: measured number, threshold, verdict.

Usage: `report.py [results file]`; the default is `results.json` next to this file.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ALL = "all"
H1_GAP_POINTS = 10.0
H2_WITHIN_POINTS = 5.0
H3_GAP_NATS = 2.0
H4_WITHIN_NATS = 1.0
PINNED_BELOW = 0.10
PINNED_ABOVE = 0.90
HELD, FAILED = "held", "failed"
PINNED = "not decided: both arms below 10 % or both above 90 %"
CEILING = "not decided: every arm above 90 % exact match"
DIVERGED = "not decided: a seed diverged"


def per_seed(runs: list[dict], group: str, key: str) -> list[float]:
    return [run["groups"][group][key] for run in runs]


def separated(lower: list[float], higher: list[float]) -> bool:
    return max(lower) < min(higher)


def pinned(first: float, second: float) -> bool:
    return max(first, second) < PINNED_BELOW or min(first, second) > PINNED_ABOVE


def show(values: list[float], scale: float, digits: int) -> str:
    return ", ".join(f"{scale * value:.{digits}f}" for value in values)


def print_arms(arms: dict[str, list[dict]], buckets: list[str]) -> None:
    for arm, runs in arms.items():
        first = runs[0]
        print(
            f"{arm}: vocabulary {first['vocab_size']}, parameters {first['token_embedding_parameters']:,} "
            f"(token embedding) + {first['other_parameters']:,}, {first['sequence_tokens']} tokens a row"
        )
        accuracy, nats = per_seed(runs, ALL, "accuracy"), per_seed(runs, ALL, "answer_nats")
        print(
            f"  exact match %, seeds: {show(accuracy, 100, 2)}; mean {100 * statistics.fmean(accuracy):.2f}"
        )
        print(f"  answer nats, seeds: {show(nats, 1, 3)}; mean {statistics.fmean(nats):.3f}")
        print(f"  digit share, seeds: {show(per_seed(runs, ALL, 'digit_share'), 1, 3)}")
        print("  exact match % by operand lengths (mean of seeds):")
        cells = [f"{name} {100 * statistics.fmean(per_seed(runs, name, 'accuracy')):.2f}" for name in buckets]
        print("    " + "; ".join(cells))
        for group in ("aligned", "misaligned", "length_match", "length_mismatch"):
            share = 100 * statistics.fmean(per_seed(runs, group, "accuracy"))
            loss = statistics.fmean(per_seed(runs, group, "answer_nats"))
            print(
                f"  {group}: {runs[0]['groups'][group]['problems']} problems, {share:.2f} %, {loss:.3f} nats"
            )
        rate = statistics.fmean(run["steady_sequences_per_second"] for run in runs)
        wall = statistics.fmean(run["wall_seconds"] for run in runs)
        print(f"  {rate:,.0f} sequences/s steady, {wall:.1f} s per run, probes included")
        for run in runs:
            curve = [
                f"{p['step']}: {100 * p['probe_accuracy']:.1f} % / {p['probe_answer_nats']:.2f}"
                for p in run["history"]
            ]
            print(f"  seed {run['seed']} probe (step: exact match / answer nats): " + "; ".join(curve))


def print_hypotheses(arms: dict[str, list[dict]]) -> None:
    accuracy = {arm: statistics.fmean(per_seed(runs, ALL, "accuracy")) for arm, runs in arms.items()}
    nats = {arm: per_seed(runs, ALL, "answer_nats") for arm, runs in arms.items()}
    mean_nats = {arm: statistics.fmean(values) for arm, values in nats.items()}

    gap = 100 * (accuracy["r2l3"] - accuracy["l2r3"])
    reached = HELD if gap >= H1_GAP_POINTS else FAILED
    verdict = PINNED if pinned(accuracy["r2l3"], accuracy["l2r3"]) else reached
    print(f"H1 r2l3 - l2r3 exact match: {gap:+.2f} points (threshold >= {H1_GAP_POINTS}): {verdict}")

    gap = 100 * (accuracy["digit"] - accuracy["r2l3"])
    reached = HELD if abs(gap) <= H2_WITHIN_POINTS else FAILED
    verdict = PINNED if pinned(accuracy["digit"], accuracy["r2l3"]) else reached
    print(f"H2 digit - r2l3 exact match: {gap:+.2f} points (threshold within {H2_WITHIN_POINTS}): {verdict}")

    ceiling = min(accuracy.values()) > PINNED_ABOVE
    gap = mean_nats["l2r3"] - mean_nats["r2l3"]
    reached = HELD if gap >= H3_GAP_NATS and separated(nats["r2l3"], nats["l2r3"]) else FAILED
    verdict = CEILING if ceiling else reached
    print(f"H3 l2r3 - r2l3 answer nats: {gap:+.3f} (threshold >= {H3_GAP_NATS}, seeds separated): {verdict}")

    gap = mean_nats["digit"] - mean_nats["r2l3"]
    reached = HELD if abs(gap) <= H4_WITHIN_NATS else FAILED
    verdict = CEILING if ceiling else reached
    print(f"H4 digit - r2l3 answer nats: {gap:+.3f} (threshold within {H4_WITHIN_NATS}): {verdict}")


def main(results_path: Path) -> int:
    metrics = json.loads(results_path.read_text())["runs"][0]["metrics"]
    print("self checks passed:", ", ".join(metrics["self_checks"]))
    arms = defaultdict(list)
    for run in metrics["arm_runs"]:
        arms[run["arm"]].append(run)
    diverged = [f"{run['arm']} seed {run['seed']}" for run in metrics["arm_runs"] if run["diverged"]]
    if diverged:
        print(f"H1 to H4 {DIVERGED}: {', '.join(diverged)}")
        return 0
    buckets = [name for name in arms["digit"][0]["groups"] if "+" in name]
    print_arms(arms, buckets)
    print_hypotheses(arms)
    print(f"script wall clock: {metrics['wall_seconds']:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"))
