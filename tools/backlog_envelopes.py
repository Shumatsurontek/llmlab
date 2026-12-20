"""Generated view: each backlog experiment's wall-clock estimate next to the one the throughput ladder gives.

The ladder was measured at context 256, batch 64, float32, training only. An experiment with another context
length, with heavy evaluation or with non-training work will differ. For a sweep over model sizes the backlog
records the largest model, so the derived figure is an upper bound. The view flags, it does not decide.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import tomllib
from pathlib import Path

LADDER_RESULTS = Path("experiments") / "core-throughput-ladder" / "results.json"
BACKLOG_GLOB = "research/axes/*/backlog.toml"
DISAGREEMENT_FACTOR = 2.0
INSIDE, BELOW, ABOVE = "interpolated", "below ladder", "extrapolated"


def ladder_points(payload: dict) -> list[tuple[int, float]]:
    points = sorted(
        (run["metrics"]["parameters"], run["metrics"]["steady_tokens_per_second"]) for run in payload["runs"]
    )
    assert len(points) >= 2, "the ladder needs at least two sizes"
    return points


def tokens_per_second(parameters: int, points: list[tuple[int, float]]) -> tuple[float, str]:
    """Log-log interpolation inside the ladder; the smallest model's rate below it; 1/parameters above it."""
    assert parameters > 0, "a throughput estimate needs a parameter count"
    smallest, largest = points[0], points[-1]
    if parameters <= smallest[0]:
        return smallest[1], INSIDE if parameters == smallest[0] else BELOW
    if parameters > largest[0]:
        return largest[1] * largest[0] / parameters, ABOVE
    for (low, low_rate), (high, high_rate) in itertools.pairwise(points):
        if low <= parameters <= high:
            share = (math.log(parameters) - math.log(low)) / (math.log(high) - math.log(low))
            return math.exp(math.log(low_rate) + share * (math.log(high_rate) - math.log(low_rate))), INSIDE
    raise AssertionError(f"{parameters} parameters fell through a sorted ladder")


def envelope_row(experiment: dict, points: list[tuple[int, float]]) -> dict:
    parameters, tokens = experiment["parameters"], experiment["tokens"]
    row = {
        "id": experiment["id"],
        "tier": experiment["tier"],
        "parameters": parameters,
        "tokens": tokens,
        "backlog_hours": experiment["wall_hours"],
        "ladder_hours": None,
        "basis": "no training tokens",
        "flag": "",
    }
    if experiment["tier"] != 0:
        return row | {"basis": "not this machine"}
    if parameters <= 0 or tokens <= 0:
        return row
    rate, basis = tokens_per_second(parameters, points)
    hours = tokens / rate / 3600
    ratio = experiment["wall_hours"] / hours
    disagrees = ratio > DISAGREEMENT_FACTOR or ratio < 1 / DISAGREEMENT_FACTOR
    return row | {
        "ladder_hours": hours,
        "basis": basis,
        "flag": f"backlog is {ratio:.1f}x the ladder" if disagrees else "",
    }


def collect(root: Path) -> list[dict]:
    points = ladder_points(json.loads((root / LADDER_RESULTS).read_text()))
    rows = []
    for path in sorted(root.glob(BACKLOG_GLOB)):
        for experiment in tomllib.loads(path.read_text()).get("experiment", []):
            rows.append(envelope_row(experiment, points) | {"axis": path.parent.name})
    return rows


def render(rows: list[dict]) -> list[str]:
    lines = [
        "| axis | experiment | tier | parameters | tokens | backlog h | ladder h | basis | flag |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        ladder = "" if row["ladder_hours"] is None else f"{row['ladder_hours']:.2f}"
        lines.append(
            f"| {row['axis']} | {row['id']} | {row['tier']} | {row['parameters']:,} | {row['tokens']:,} | "
            f"{row['backlog_hours']:.2f} | {ladder} | {row['basis']} | {row['flag']} |"
        )
    local = [row for row in rows if row["tier"] == 0]
    timed = [row for row in local if row["ladder_hours"] is not None]
    lines.append("")
    backlog_all = sum(row["backlog_hours"] for row in local)
    backlog_timed = sum(row["backlog_hours"] for row in timed)
    ladder_timed = sum(row["ladder_hours"] for row in timed)
    disagreeing = sum(1 for row in timed if row["flag"])
    lines.append(
        f"tier 0: {len(local)} experiments, {backlog_all:.1f} h in the backlogs; "
        f"{len(timed)} have training tokens: {backlog_timed:.1f} h in the backlogs "
        f"against {ladder_timed:.1f} h from the ladder; "
        f"{disagreeing} disagree by more than {DISAGREEMENT_FACTOR:.0f}x"
    )
    return lines


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    if not (root / LADDER_RESULTS).is_file():
        print(f"blocked: {LADDER_RESULTS} is missing; run core-throughput-ladder first", file=sys.stderr)
        return 2
    print("\n".join(render(collect(root))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
