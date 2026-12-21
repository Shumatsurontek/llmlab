"""Print each optimizer's learning-rate curve, its best trial over three seeds, and the hypotheses."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

THREE_SEED_THRESHOLD_NATS = 0.023
SGD_GAP_THRESHOLD_NATS = 0.10
SENSITIVITY_BAND_NATS = 0.05
SEEDS_PER_BEST = 3
BASELINE_RATE = 0.006
BASELINE_SEED_1_NATS = 1.5520
BASELINE_RECORDED_MEANS_NATS = (1.5507, 1.5577)
REPEAT_SPREAD_NATS = 0.012
ADAPTIVE_ARMS = ("adamw", "adafactor", "lion")
REFERENCE_ARM = "adamw"
SGD_ARM = "sgd-nesterov"
MUON_ARM = "muon-adamw"
THROUGHPUT_FLOORS = {"muon-adamw": 0.80, "adafactor": 0.60}
EXPECTED_STATE_BYTES = {
    "sgd-nesterov": 3_417_088,
    "adamw": 6_834_320,
    "adafactor": 45_200,
    "lion": 3_417_088,
    "muon-adamw": 3_688_448,
}
HERE = Path(__file__).parent


def summarise(arm: str, runs: list[dict], recorded_choice: float | None) -> dict:
    tuning = sorted((run for run in runs if run["phase"] == "tuning"), key=lambda run: run["learning_rate"])
    finite = [run for run in tuning if not run["diverged"]]
    best = min(finite, key=lambda run: (run["val_loss_nats"], run["learning_rate"])) if finite else None
    chosen = None if best is None else best["learning_rate"]
    assert chosen == recorded_choice, f"{arm}: the run selected {recorded_choice}, the report finds {chosen}"
    at_best = [run for run in runs if run["learning_rate"] == chosen and not run["diverged"]]
    losses = [run["val_loss_nats"] for run in at_best]
    complete = len(losses) == SEEDS_PER_BEST
    completed = [run for run in runs if not run["diverged"]]
    failed = [run for run in runs if run["diverged"] or not run["beats_unigram_baseline"]]
    return {
        "arm": arm,
        "tuning": tuning,
        "best": best,
        "on_edge": best is not None and chosen in (tuning[0]["learning_rate"], tuning[-1]["learning_rate"]),
        "losses": losses,
        "mean": statistics.fmean(losses) if complete else None,
        "stdev": statistics.stdev(losses) if complete else None,
        "failed_runs": len(failed),
        "runs": len(runs),
        "bytes_per_second": (
            statistics.fmean(run["steady_bytes_per_second"] for run in completed) if completed else None
        ),
        "state_bytes": sorted({run["optimizer_state_bytes"] for run in completed}),
    }


def print_arm(summary: dict) -> None:
    best = summary["best"]
    print(f"\n{summary['arm']}: validation loss in nats per byte against learning rate, tuning seed")
    for trial in summary["tuning"]:
        if trial["diverged"]:
            print(f"  {trial['learning_rate']:>10.6g}  diverged ({trial['divergence']})")
            continue
        gap = trial["val_loss_nats"] - best["val_loss_nats"]
        mark = "  <- best" if trial is best else ""
        print(f"  {trial['learning_rate']:>10.6g}  {trial['val_loss_nats']:.4f}  {gap:+.4f}{mark}")
    if best is None:
        print("  no finite trial: the arm has no best configuration")
        return
    near = sum(
        1
        for trial in summary["tuning"]
        if not trial["diverged"] and trial["val_loss_nats"] - best["val_loss_nats"] <= SENSITIVITY_BAND_NATS
    )
    print(f"  trials within {SENSITIVITY_BAND_NATS} nats of the best: {near} of {len(summary['tuning'])}")
    if summary["on_edge"]:
        print("  the best trial is on the edge of the grid: the optimum is not bracketed")
    seeds = ", ".join(f"{loss:.4f}" for loss in summary["losses"])
    if summary["mean"] is None:
        finite = f"{len(summary['losses'])} finite of {SEEDS_PER_BEST}"
        print(f"  best lr {best['learning_rate']:g}: {finite} ({seeds})")
    else:
        print(
            f"  best lr {best['learning_rate']:g}: seeds {seeds}; "
            f"mean {summary['mean']:.4f}, stdev {summary['stdev']:.4f}"
        )
    print(f"  runs diverged or above the unigram baseline: {summary['failed_runs']} of {summary['runs']}")
    print(f"  optimizer state bytes {summary['state_bytes']}; {summary['bytes_per_second']:,.0f} bytes/s")


def undecided(summaries: dict[str, dict], arms: tuple[str, ...]) -> str | None:
    missing = [arm for arm in arms if arm not in summaries or summaries[arm]["mean"] is None]
    if missing:
        return (
            f"not decided: fewer than {SEEDS_PER_BEST} finite seeds at the best rate of {', '.join(missing)}"
        )
    return None


def edge_note(summaries: dict[str, dict], arms: tuple[str, ...]) -> str:
    on_edge = [arm for arm in arms if summaries[arm]["on_edge"]]
    return f" [optimum not bracketed for: {', '.join(on_edge)}]" if on_edge else ""


def verdict(held: bool) -> str:
    return "held" if held else "failed"


def print_adaptive_spread(summaries: dict[str, dict]) -> None:
    blocked = undecided(summaries, ADAPTIVE_ARMS)
    if blocked:
        print(f"H1 {blocked}")
        return
    means = {arm: summaries[arm]["mean"] for arm in ADAPTIVE_ARMS}
    spread = max(means.values()) - min(means.values())
    print(
        f"H1 spread of {', '.join(ADAPTIVE_ARMS)}: {spread:.4f} nats "
        f"(threshold <= {THREE_SEED_THRESHOLD_NATS}): {verdict(spread <= THREE_SEED_THRESHOLD_NATS)}"
        f"{edge_note(summaries, ADAPTIVE_ARMS)}"
    )
    for arm in ADAPTIVE_ARMS[1:]:
        print(f"   {arm} against {REFERENCE_ARM}: {means[arm] - means[REFERENCE_ARM]:+.4f} nats")


def print_gap(label: str, arm: str, summaries: dict[str, dict], threshold: float, above: bool) -> None:
    blocked = undecided(summaries, (arm, REFERENCE_ARM))
    if blocked:
        print(f"{label} {blocked}")
        return
    gap = summaries[arm]["mean"] - summaries[REFERENCE_ARM]["mean"]
    held = gap >= threshold if above else gap < threshold
    bound = f">= {threshold:+.3f}" if above else f"< {threshold:+.3f}"
    print(
        f"{label} {arm} against {REFERENCE_ARM}: {gap:+.4f} nats (threshold {bound}): {verdict(held)}"
        f"{edge_note(summaries, (arm, REFERENCE_ARM))}"
    )


def print_throughput(summaries: dict[str, dict]) -> None:
    reference = summaries[REFERENCE_ARM]["bytes_per_second"]
    for arm, floor in THROUGHPUT_FLOORS.items():
        rate = summaries[arm]["bytes_per_second"] if arm in summaries else None
        if rate is None or reference is None:
            print(f"H4 not decided: no completed run for {arm} or {REFERENCE_ARM}")
            continue
        ratio = rate / reference
        bound = f"threshold >= {floor}"
        print(f"H4 {arm} throughput: {ratio:.3f} of {REFERENCE_ARM} ({bound}): {verdict(ratio >= floor)}")


def print_checks(summaries: dict[str, dict]) -> None:
    repeats = [
        run
        for run in summaries[REFERENCE_ARM]["tuning"]
        if run["learning_rate"] == BASELINE_RATE and not run["diverged"]
    ]
    if len(repeats) == 1:
        drift = repeats[0]["val_loss_nats"] - BASELINE_SEED_1_NATS
        held = abs(drift) <= REPEAT_SPREAD_NATS
        print(
            f"check: {REFERENCE_ARM} at {BASELINE_RATE:g}, seed 1, against the recorded "
            f"{BASELINE_SEED_1_NATS}: {drift:+.4f} nats (threshold +/- {REPEAT_SPREAD_NATS}): {verdict(held)}"
        )
    else:
        print(f"check: not decided, {len(repeats)} finite {REFERENCE_ARM} trials at {BASELINE_RATE:g}")
    for arm, expected in EXPECTED_STATE_BYTES.items():
        measured = summaries[arm]["state_bytes"] if arm in summaries else []
        print(
            f"check: {arm} state bytes {measured} (expected [{expected}]): {verdict(measured == [expected])}"
        )


def main() -> int:
    metrics = json.loads((HERE / "results.json").read_text())["runs"][0]["metrics"]
    print(f"{len(metrics['self_checks'])} self checks passed: {', '.join(metrics['self_checks'])}")
    by_arm = defaultdict(list)
    for run in metrics["arm_runs"]:
        by_arm[run["arm"]].append(run)
    assert REFERENCE_ARM in by_arm, f"the results hold no {REFERENCE_ARM} run"
    summaries = {
        arm: summarise(arm, runs, metrics["selected_learning_rates"][arm]) for arm, runs in by_arm.items()
    }
    for summary in summaries.values():
        print_arm(summary)
    print(f"\nthreshold for a difference of 3-seed means: {THREE_SEED_THRESHOLD_NATS} nats")
    recorded = " and ".join(f"{mean:.4f}" for mean in BASELINE_RECORDED_MEANS_NATS)
    print(f"recorded tuned AdamW (lr {BASELINE_RATE:g}, decay 0.3), 3-seed means: {recorded}")
    print_adaptive_spread(summaries)
    print_gap("H2", SGD_ARM, summaries, SGD_GAP_THRESHOLD_NATS, above=True)
    print_gap("H3", MUON_ARM, summaries, -THREE_SEED_THRESHOLD_NATS, above=False)
    print_throughput(summaries)
    print_checks(summaries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
