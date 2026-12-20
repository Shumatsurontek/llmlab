"""Print the ALiBi arm against the recorded learned and rotary arms, and its loss on longer windows."""

import json
import statistics
import sys
from pathlib import Path

NATS_TO_BITS = 1.4426950408889634
THREE_SEED_THRESHOLD_NATS = 0.023
HERE = Path(__file__).parent


def main() -> int:
    metrics = json.loads((HERE / "results.json").read_text())["runs"][0]["metrics"]
    earlier = json.loads((HERE.parent / "arch-rope-vs-learned" / "results.json").read_text())
    recorded = {}
    for run in earlier["runs"][0]["metrics"]["arm_runs"]:
        recorded.setdefault(run["arm"], []).append(run)
    print("self checks passed:", ", ".join(metrics["self_checks"]))
    runs = metrics["arm_runs"]
    for run in runs:
        rate = run["steady_tokens_per_second"]
        print(f"alibi seed {run['seed']}  val {run['val_loss_nats']:.4f} nats  {rate:,.0f} tok/s")
    mean = statistics.fmean(run["val_loss_nats"] for run in runs)
    learned = statistics.fmean(run["val_loss_nats"] for run in recorded["learned"])
    rotary = statistics.fmean(run["val_loss_nats"] for run in recorded["rope"])
    print(f"mean alibi {mean:.4f}; recorded learned {learned:.4f}, recorded rotary {rotary:.4f}")
    print(
        f"H2 gain over learned positions: {learned - mean:+.4f} nats (threshold {THREE_SEED_THRESHOLD_NATS})"
    )
    print(f"   against rotary: {rotary - mean:+.4f} nats")
    for factor in sorted(runs[0]["longer_windows"], key=int):
        everything = statistics.fmean(run["longer_windows"][factor]["all_positions_nats"] for run in runs)
        seen = statistics.fmean(run["longer_windows"][factor]["seen_positions_nats"] for run in runs)
        unseen = statistics.fmean(run["longer_windows"][factor]["unseen_positions_nats"] for run in runs)
        delta = (everything - mean) * NATS_TO_BITS
        print(
            f"x{factor} length: all {everything:.4f}, seen positions {seen:.4f}, unseen {unseen:.4f} nats; "
            f"against trained length {delta:+.4f} bits/byte"
        )
    speed = statistics.fmean(run["steady_tokens_per_second"] for run in runs)
    base = statistics.fmean(run["steady_tokens_per_second"] for run in recorded["learned"])
    print(f"H3 throughput cost against recorded learned: {100 * (1 - speed / base):.1f} % (bound 15 %)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
