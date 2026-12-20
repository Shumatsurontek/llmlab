"""Print the learning-rate x weight-decay grid of 3-seed mean validation loss and the gain."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

BASELINE = (6e-3, 0.3)
SEEDS_PER_CELL = 3
THRESHOLD_NATS = 0.023
REPEAT_BOUND_NATS = 0.01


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
    worst_rate = max(rates)
    margins = [means[worst_rate, d] - means[best] for d in decays]
    print(f"H1 lr={worst_rate} above the best cell, per decay: " + ", ".join(f"{m:.4f}" for m in margins))
    at_baseline_rate = [means[BASELINE[0], d] for d in decays]
    decay_margin = means[BASELINE[0], max(decays)] - min(at_baseline_rate)
    print(f"H2 decay {max(decays)} above the best decay at lr={BASELINE[0]}: {decay_margin:.4f}")
    print(f"H3 best cell below the repeated baseline cell: {gain:.4f}")
    print(f"thresholds: H1 and H2 need more than {THRESHOLD_NATS}, H3 needs less")
    earlier = json.loads(
        (Path(__file__).parent.parent / "opt-adamw-weak-baseline" / "results.json").read_text()
    )
    before = {
        run["overrides"]["train.seed"]: run["metrics"]["val_loss_nats"]
        for run in earlier["runs"]
        if (run["overrides"]["train.learning_rate"], run["overrides"]["train.weight_decay"]) == BASELINE
    }
    after = {
        run["overrides"]["train.seed"]: run["metrics"]["val_loss_nats"]
        for run in payload["runs"]
        if (run["overrides"]["train.learning_rate"], run["overrides"]["train.weight_decay"]) == BASELINE
    }
    assert sorted(before) == sorted(after), "the repeated cell must use the seeds of the earlier sweep"
    shift = statistics.fmean(after.values()) - statistics.fmean(before.values())
    print(f"Check repeated cell against the earlier sweep: mean {shift:+.4f} (bound {REPEAT_BOUND_NATS})")
    for seed in sorted(before):
        print(f"  seed {seed}: {before[seed]:.4f} then {after[seed]:.4f} ({after[seed] - before[seed]:+.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
