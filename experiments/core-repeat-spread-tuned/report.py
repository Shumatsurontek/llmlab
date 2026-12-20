"""Print the range of same-seed repeats at the tuned setting and where the earlier sweep's values fall."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EARLIER_SPREAD_NATS = 0.0029
WIDENING_NATS = 0.003
CELL = (0.006, 0.3)
HERE = Path(__file__).parent


def cell_values(path: Path) -> dict[int, list[float]]:
    values = defaultdict(list)
    for run in json.loads(path.read_text())["runs"]:
        overrides = run["overrides"]
        if (overrides["train.learning_rate"], overrides["train.weight_decay"]) == CELL:
            values[overrides["train.seed"]].append(run["metrics"]["val_loss_nats"])
    return values


def main() -> int:
    repeats = cell_values(HERE / "results.json")
    first = cell_values(HERE.parent / "opt-adamw-weak-baseline" / "results.json")
    second = cell_values(HERE.parent / "opt-adamw-grid-extension" / "results.json")
    for seed in sorted(repeats):
        values = sorted(repeats[seed])
        low, high = values[0], values[-1]
        print(f"seed {seed}: " + ", ".join(f"{v:.4f}" for v in values))
        print(f"  H1 range {high - low:.4f} nats (same-seed spread at lr 1e-3: {EARLIER_SPREAD_NATS})")
        print(f"  mean {statistics.fmean(values):.4f}, stdev {statistics.stdev(values):.4f}")
        for label, earlier in (("weak-baseline", first[seed][0]), ("grid-extension", second[seed][0])):
            inside = low - WIDENING_NATS <= earlier <= high + WIDENING_NATS
            print(f"  {label} recorded {earlier:.4f}: {'inside' if inside else 'outside'} the widened range")
    return 0


if __name__ == "__main__":
    sys.exit(main())
