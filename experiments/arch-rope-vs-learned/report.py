"""Print per-arm means, the rotary gain against the noise threshold, and the extrapolation gap."""

import json
import statistics
import sys
from pathlib import Path

NATS_TO_BITS = 1.4426950408889634
THREE_SEED_THRESHOLD_NATS = 0.023


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    metrics = payload["runs"][0]["metrics"]
    print("self checks passed:", ", ".join(metrics["self_checks"]))
    arms = {}
    for run in metrics["arm_runs"]:
        arms.setdefault(run["arm"], []).append(run)
        print(
            f"{run['arm']:<8} seed {run['seed']}  val {run['val_loss_nats']:.4f} nats  "
            f"{run['steady_tokens_per_second']:>9,.0f} tok/s  {run['parameters']:,} parameters"
        )
    mean = {arm: statistics.fmean(r["val_loss_nats"] for r in runs) for arm, runs in arms.items()}
    speed = {arm: statistics.fmean(r["steady_tokens_per_second"] for r in runs) for arm, runs in arms.items()}
    gain = mean["learned"] - mean["rope"]
    print(f"mean learned {mean['learned']:.4f}, mean rope {mean['rope']:.4f}")
    print(f"H1 rotary gain: {gain:+.4f} nats (threshold {THREE_SEED_THRESHOLD_NATS})")
    per_seed = [
        a["val_loss_nats"] - b["val_loss_nats"] for a, b in zip(arms["learned"], arms["rope"], strict=True)
    ]
    print("   per-seed gains: " + ", ".join(f"{g:+.4f}" for g in per_seed))
    inside = statistics.fmean(r["trained_length_second_half_nats"] for r in arms["rope"])
    first = statistics.fmean(r["double_length_first_half_nats"] for r in arms["rope"])
    beyond = statistics.fmean(r["double_length_second_half_nats"] for r in arms["rope"])
    print(f"rope, trained length, positions 128-255: {inside:.4f} nats")
    print(f"rope, double length, positions 0-255:    {first:.4f} nats")
    print(f"rope, double length, positions 256-511:  {beyond:.4f} nats")
    print(f"H2 extrapolation gap: {(beyond - inside) * NATS_TO_BITS:+.4f} bits/byte (threshold +0.10)")
    cost = 100 * (1 - speed["rope"] / speed["learned"])
    print(f"H3 throughput cost of the rotation: {cost:.1f} % (bound 15 %)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
