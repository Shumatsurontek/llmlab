"""Print validation bits per byte per tokenizer arm, the gain over bytes, and last-versus-best overfitting."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

NATS_TO_BITS = 1.4426950408889634


def main() -> int:
    payload = json.loads((Path(__file__).parent / "results.json").read_text())
    arms = defaultdict(list)
    for run in payload["runs"]:
        arm = run["name"].rsplit("-s", 1)[0]
        metrics = run["metrics"]
        curve = [
            point["val_loss"] * NATS_TO_BITS / metrics["bytes_per_token"]
            for point in run["history"]
            if point["val_loss"] is not None
        ]
        arms[arm].append((metrics["val_bits_per_byte"], min(curve), metrics["bytes_per_token"], metrics))
    byte = statistics.fmean(final for final, *_ in arms["byte"])
    header = f"{'arm':<26}{'bytes/tok':>10}{'steps':>7}{'final bpb':>11}{'best bpb':>10}"
    print(header + f"{'vs byte':>9}{'last-best':>11}")
    for arm, runs in arms.items():
        final = statistics.fmean(r[0] for r in runs)
        best = statistics.fmean(r[1] for r in runs)
        print(
            f"{arm:<26}{runs[0][2]:>10.3f}{runs[0][3]['steps']:>7}{final:>11.4f}{best:>10.4f}"
            f"{100 * (final - byte) / byte:>8.1f}%{final - best:>11.4f}"
        )
    for arm, runs in arms.items():
        print(f"{arm:<26} seeds: " + ", ".join(f"{r[0]:.4f}" for r in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
