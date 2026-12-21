"""Print the paired shift between loaded and quiet runs, split by which of the two ran first."""

import json
import math
import statistics
import sys
from pathlib import Path

SHIFT_THRESHOLD_NATS = 0.006
STANDARD_ERRORS_REQUIRED = 2.2
SLOWDOWN_THRESHOLD = 0.05


def summary(values: list) -> tuple:
    mean = statistics.fmean(values)
    return mean, statistics.stdev(values) / math.sqrt(len(values))


def main() -> int:
    metrics = json.loads((Path(__file__).parent / "results.json").read_text())["runs"][0]["metrics"]
    pairs = {}
    for run in metrics["condition_runs"]:
        pairs.setdefault((run["seed"], run["repeat"]), {})[run["condition"]] = run
    shifts, position_shifts, by_order = [], [], {"quiet": [], "loaded": []}
    for (seed, repeat), pair in sorted(pairs.items()):
        quiet, loaded = pair["quiet"], pair["loaded"]
        shift = loaded["val_loss_nats"] - quiet["val_loss_nats"]
        first = "quiet" if quiet["position"] == 0 else "loaded"
        shifts.append(shift)
        by_order[first].append(shift)
        position_shifts.append(shift if first == "quiet" else -shift)
        print(
            f"seed {seed} repeat {repeat} ({first} first): quiet {quiet['val_loss_nats']:.4f}, "
            f"loaded {loaded['val_loss_nats']:.4f}, loaded minus quiet {shift:+.4f}"
        )
    mean, error = summary(shifts)
    negative = sum(shift < 0 for shift in shifts)
    distance = abs(mean) / error if error > 0 else math.inf
    held = mean <= -SHIFT_THRESHOLD_NATS and distance >= STANDARD_ERRORS_REQUIRED
    print(
        f"H1 loaded minus quiet over {len(shifts)} pairs: mean {mean:+.4f} +/- {error:.4f} "
        f"({distance:.1f} standard errors), {negative} negative: {'held' if held else 'FAILED'}"
    )
    for first, values in by_order.items():
        order_mean, order_error = summary(values)
        print(
            f"   pairs with the {first} run first: {order_mean:+.4f} +/- {order_error:.4f} over {len(values)}"
        )
    position_mean, position_error = summary(position_shifts)
    held = abs(position_mean) < SHIFT_THRESHOLD_NATS
    print(
        f"H2 second minus first of a pair, whatever the condition: {position_mean:+.4f} +/- "
        f"{position_error:.4f}: {'held' if held else 'FAILED'}"
    )
    speeds = {
        condition: statistics.fmean(
            run["steady_tokens_per_second"]
            for run in metrics["condition_runs"]
            if run["condition"] == condition
        )
        for condition in ("quiet", "loaded")
    }
    slowdown = 1 - speeds["loaded"] / speeds["quiet"]
    verdict = "held" if slowdown >= SLOWDOWN_THRESHOLD else "FAILED"
    print(f"H3 slowdown under load: {100 * slowdown:.1f} %: {verdict}")
    quiet = [run["val_loss_nats"] for run in metrics["condition_runs"] if run["condition"] == "quiet"]
    loaded = [run["val_loss_nats"] for run in metrics["condition_runs"] if run["condition"] == "loaded"]
    print(
        f"quiet runs: stdev {statistics.stdev(quiet):.4f}; loaded runs: stdev {statistics.stdev(loaded):.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
