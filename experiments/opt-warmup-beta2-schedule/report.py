"""Print the 3-seed mean of every warmup x beta2 cell at both learning rates and the hypothesis lines."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

THRESHOLD_NATS = 0.023
TUNED_RATE, HIGH_RATE = 0.006, 0.018
BASELINE_RANGE_NATS = (1.5390, 1.5660)
COMPARISONS = (
    ("H1", (HIGH_RATE, 0, 0.999), (HIGH_RATE, 100, 0.999)),
    ("H2", (HIGH_RATE, 0, 0.95), (HIGH_RATE, 100, 0.95)),
    ("H3", (TUNED_RATE, 0, 0.95), (TUNED_RATE, 100, 0.95)),
    ("H3", (TUNED_RATE, 0, 0.999), (TUNED_RATE, 100, 0.999)),
    ("H4", (TUNED_RATE, 100, 0.999), (TUNED_RATE, 100, 0.95)),
)


def label(cell: tuple) -> str:
    return f"lr {cell[0]}, warmup {cell[1]}, beta2 {cell[2]}"


def main() -> int:
    metrics = json.loads((Path(__file__).parent / "results.json").read_text())["runs"][0]["metrics"]
    cells = defaultdict(list)
    for run in metrics["cell_runs"]:
        cells[run["learning_rate"], run["warmup_steps"], run["beta2"]].append(run)
    means = {}
    for cell in sorted(cells):
        runs = cells[cell]
        finished = [run["val_loss_nats"] for run in runs if not run["diverged"]]
        means[cell] = statistics.fmean(finished) if len(finished) == len(runs) else None
        mean = "n/a" if means[cell] is None else f"{means[cell]:.4f}"
        spread = f"{statistics.stdev(finished):.4f}" if len(finished) >= 2 else "n/a"
        values = ", ".join(f"{loss:.4f}" for loss in finished)
        diverged = len(runs) - len(finished)
        print(f"{label(cell)}: mean {mean}, stdev {spread}, diverged {diverged}; {values}")
    for name, first, second in COMPARISONS:
        if means[first] is None or means[second] is None:
            print(f"{name} [{label(first)}] minus [{label(second)}]: a cell diverged")
        else:
            print(
                f"{name} [{label(first)}] minus [{label(second)}]: {means[first] - means[second]:+.4f} nats"
            )
    baseline = means[TUNED_RATE, 100, 0.95]
    print(f"Check baseline cell mean {baseline}, expected inside {BASELINE_RANGE_NATS}")
    print(f"threshold for a difference of 3-seed means: {THRESHOLD_NATS} nats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
