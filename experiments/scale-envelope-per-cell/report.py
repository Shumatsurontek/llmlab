"""Print each scaling experiment's per-cell wall-clock from the ladder next to the backlog's figure."""

import json
import sys
from pathlib import Path

BACKLOG_HOURS = {
    "scale-isoflop-byte-grid": 38.0,
    "scale-noise-shifts-optimal-ratio": 11.0,
    "scale-heldout-compute-extrapolation": 28.0,
    "scale-metric-induced-emergence": 5.5,
}


def main() -> int:
    metrics = json.loads((Path(__file__).parent / "results.json").read_text())["runs"][0]["metrics"]
    print("self checks passed:", ", ".join(metrics["self_checks"]))
    rates = ", ".join(f"{flops:.2e}" for flops in metrics["flops_per_second_at_ladder_points"])
    print(f"measured FLOP/s at the four ladder sizes: {rates} (the survey assumed 2.2e12)")
    for name, experiment in metrics["experiments"].items():
        s = experiment["summary"]
        print(
            f"{name}: {s['runs']} runs, {s['tokens']:.2e} tokens, {s['hours_with_evaluation']:.1f} h "
            f"with evaluation (backlog {BACKLOG_HOURS[name]} h)"
        )
        print(
            f"  longest run {s['longest_run_hours']:.2f} h ({s['longest_run_parameters']:,} parameters, "
            f"{s['longest_run_tokens']:.2e} tokens); {s['cells_needing_more_bytes_than_the_corpus']} of "
            f"{s['cells']} cells need more bytes than the pinned corpus"
        )
        print(f"  largest run {s['largest_run_tokens']:.2e} tokens")
    for row in metrics["experiments"]["scale-isoflop-byte-grid"]["rows"]:
        print(
            f"  {row['label']:>20} {row['parameters']:>11,} params {row['tokens']:.2e} tokens "
            f"x{row['copies']} {row['hours_each']:.2f} h each"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
