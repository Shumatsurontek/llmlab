"""Print the same-seed spread and the across-seed standard deviation of final validation loss."""

import json
import statistics
import sys
from pathlib import Path


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    losses = {run["name"]: run["metrics"]["val_loss_nats"] for run in payload["runs"]}
    for name, loss in losses.items():
        print(f"{name:<14}{loss:.4f}")
    same = [loss for name, loss in losses.items() if name.startswith("same-seed-")]
    seeds = [loss for name, loss in losses.items() if name.startswith("seed-")]
    assert len(same) == 3 and len(seeds) == 5, "the report expects 3 same-seed runs and 5 seeds"
    deviation = statistics.stdev(seeds)
    print(f"H1 same-seed spread (max - min): {max(same) - min(same):.4f} nats (bound 0.005)")
    print(f"H2 across-seed standard deviation: {deviation:.4f} nats (expected 0.003 to 0.02)")
    print(f"mean over seeds: {statistics.fmean(seeds):.4f} nats")
    print(f"smallest single-run difference worth reading (2 sqrt(2) s): {2.83 * deviation:.4f} nats")
    print(f"same for 3-seed means: {2.83 * deviation / 3**0.5:.4f} nats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
