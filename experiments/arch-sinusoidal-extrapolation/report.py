"""Print both sinusoidal arms against the recorded position schemes, and their loss on longer windows."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NATS_TO_BITS = 1.4426950408889634
THREE_SEED_THRESHOLD_NATS = 0.023
LEARNED_ALL_RUNS_NATS = 1.5524
LEARNED_BYTES_PER_SECOND = 485_692
HERE = Path(__file__).parent


def recorded_mean(experiment: str, arm: str) -> float:
    runs = json.loads((HERE.parent / experiment / "results.json").read_text())["runs"][0]["metrics"][
        "arm_runs"
    ]
    return statistics.fmean(run["val_loss_nats"] for run in runs if run["arm"] == arm)


def main() -> int:
    metrics = json.loads((HERE / "results.json").read_text())["runs"][0]["metrics"]
    print("self checks passed:", ", ".join(metrics["self_checks"]))
    arms = defaultdict(list)
    for run in metrics["arm_runs"]:
        arms[run["arm"]].append(run)
    means = {}
    for arm, runs in arms.items():
        losses = [run["val_loss_nats"] for run in runs]
        means[arm] = statistics.fmean(losses)
        rate = statistics.fmean(run["steady_tokens_per_second"] for run in runs)
        print(f"{arm}: seeds {', '.join(f'{loss:.4f}' for loss in losses)}; mean {means[arm]:.4f} nats")
        for factor in sorted(runs[0]["longer_windows"], key=int):
            everything = statistics.fmean(run["longer_windows"][factor]["all_positions_nats"] for run in runs)
            unseen = statistics.fmean(run["longer_windows"][factor]["unseen_positions_nats"] for run in runs)
            delta = (everything - means[arm]) * NATS_TO_BITS
            print(f"  x{factor}: all {everything:.4f}, unseen {unseen:.4f} nats; H1 {delta:+.4f} bits/byte")
        print(f"  H4 throughput against learned: {100 * (rate / LEARNED_BYTES_PER_SECOND - 1):+.1f} %")
    gap = means["matched"] - LEARNED_ALL_RUNS_NATS
    print(f"H2 matched against learned ({LEARNED_ALL_RUNS_NATS}): {gap:+.4f}")
    print(f"H3 unit against matched: {means['unit'] - means['matched']:+.4f}")
    print(f"recorded rotary {recorded_mean('arch-rope-vs-learned', 'rope'):.4f}", end="; ")
    print(f"recorded ALiBi {recorded_mean('arch-alibi-extrapolation', 'alibi'):.4f}")
    print(f"threshold for 3-seed means: {THREE_SEED_THRESHOLD_NATS} nats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
