"""Print each arm's 3-seed mean, the differences between arms and the checks of the five hypotheses."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

THRESHOLD_NATS = 0.023
SHAKESPEARE_SEED_STDEV_NATS = 0.014
SHAKESPEARE_STEADY_BYTES_PER_SECOND = 487_000
BASELINE_ARM = "ctx256"


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    arms = defaultdict(list)
    for run in payload["runs"]:
        arms[run["name"].rsplit("-s", 1)[0]].append(run["metrics"])
    means = {}
    for arm, runs in arms.items():
        losses = [run["val_loss_nats"] for run in runs]
        means[arm] = statistics.fmean(losses)
        speed = statistics.fmean(run["steady_tokens_per_second"] for run in runs)
        print(
            f"{arm:>14}: mean {means[arm]:.4f} nats, stdev {statistics.stdev(losses):.4f}, "
            f"seeds {', '.join(f'{loss:.4f}' for loss in losses)}; {speed:,.0f} bytes/s"
        )
    everything = [run for runs in arms.values() for run in runs]
    unigram = everything[0]["unigram_baseline_nats"]
    beaten = all(run["beats_unigram_baseline"] for run in everything)
    print(f"H1 unigram baseline {unigram:.4f} nats; all runs beat it: {beaten}")
    transfer = means["lr0.001-wd0.1"] - means[BASELINE_ARM]
    print(f"H2 tuned setting against the original default: {transfer:+.4f} nats")
    print(f"H3 context 128 against context 256: {means['ctx128'] - means[BASELINE_ARM]:+.4f} nats")
    spread = statistics.stdev(run["val_loss_nats"] for run in arms[BASELINE_ARM])
    print(f"H4 seed stdev of {BASELINE_ARM}: {spread:.4f} (Shakespeare: {SHAKESPEARE_SEED_STDEV_NATS})")
    speed = statistics.fmean(run["steady_tokens_per_second"] for run in arms[BASELINE_ARM])
    print(
        f"H5 throughput against Shakespeare: {100 * (speed / SHAKESPEARE_STEADY_BYTES_PER_SECOND - 1):+.1f} %"
    )
    print(f"threshold for a difference of 3-seed means: {THRESHOLD_NATS} nats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
