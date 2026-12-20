"""Print the learning-rate x weight-decay grid of 3-seed mean validation loss and the gain."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BASELINE = (1e-3, 0.1)
SEEDS_PER_CELL = 3


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    cells = defaultdict(list)
    for run in payload["runs"]:
        key = (run["overrides"]["train.learning_rate"], run["overrides"]["train.weight_decay"])
        cells[key].append(run["metrics"]["val_loss_nats"])
    assert all(len(v) == SEEDS_PER_CELL for v in cells.values()), "every cell needs all of its seeds"
    rates = sorted({rate for rate, _ in cells})
    decays = sorted({decay for _, decay in cells})
    print("mean (stdev) validation loss in nats per byte; rows = learning rate, columns = weight decay")
    print(f"{'lr':>8}" + "".join(f"{decay:>18}" for decay in decays))
    for rate in rates:
        row = "".join(
            f"{statistics.fmean(cells[rate, d]):>10.4f} ({statistics.stdev(cells[rate, d]):.4f})"
            for d in decays
        )
        print(f"{rate:>8}{row}")
    means = {key: statistics.fmean(values) for key, values in cells.items()}
    best = min(means, key=means.get)
    gain = means[BASELINE] - means[best]
    print(f"baseline lr={BASELINE[0]} wd={BASELINE[1]}: {means[BASELINE]:.4f}")
    print(f"best     lr={best[0]} wd={best[1]}: {means[best]:.4f}")
    print(f"H1 gain of the best cell over the baseline: {gain:.4f} nats (threshold 0.03)")
    for rate in rates:
        by_decay = [means[rate, d] for d in decays]
        print(f"weight-decay effect at lr={rate}: {max(by_decay) - min(by_decay):.4f} nats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
