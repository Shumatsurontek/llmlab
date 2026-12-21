"""Print quiet and loaded repeats per seed, the shift between conditions and the slowdown."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SHIFT_THRESHOLD_NATS = 0.006
SLOWDOWN_THRESHOLD = 0.05
RECORDED_RANGE_NATS = {1: (1.5475, 1.5567), 2: (1.5367, 1.5485)}


def main() -> int:
    metrics = json.loads((Path(__file__).parent / "results.json").read_text())["runs"][0]["metrics"]
    cells = defaultdict(list)
    for run in metrics["condition_runs"]:
        cells[run["seed"], run["condition"]].append(run)
    for seed in sorted({seed for seed, _ in cells}):
        means, speeds = {}, {}
        for condition in ("quiet", "loaded"):
            losses = [run["val_loss_nats"] for run in cells[seed, condition]]
            means[condition] = statistics.fmean(losses)
            speeds[condition] = statistics.fmean(
                run["steady_tokens_per_second"] for run in cells[seed, condition]
            )
            values = ", ".join(f"{loss:.4f}" for loss in losses)
            mean, speed = means[condition], speeds[condition]
            print(f"seed {seed} {condition:>6}: {values}; mean {mean:.4f}; {speed:,.0f} bytes/s")
        shift = means["loaded"] - means["quiet"]
        print(f"  H1 loaded minus quiet: {shift:+.4f} nats (threshold {SHIFT_THRESHOLD_NATS})")
        print(f"  H2 slowdown under load: {100 * (1 - speeds['loaded'] / speeds['quiet']):.1f} %")
        low, high = RECORDED_RANGE_NATS[seed]
        inside = all(low <= run["val_loss_nats"] <= high for run in cells[seed, "quiet"])
        print(f"  H3 quiet runs inside the recorded range {low} to {high}: {inside}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
