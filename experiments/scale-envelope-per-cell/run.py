"""Wall-clock of every cell of the scaling-law grids, from the measured throughput ladder. Trains nothing."""

import itertools
import json
import math
import sys
from pathlib import Path

LADDER_RESULTS = Path(__file__).resolve().parent.parent / "core-throughput-ladder" / "results.json"
VOCABULARY_AND_POSITIONS = 514
SECONDS_PER_HOUR = 3600.0
FLOPS_PER_PARAMETER_TOKEN = 6


def parameters_of(width: int, layers: int) -> int:
    return layers * (12 * width * width + 4 * width) + VOCABULARY_AND_POSITIONS * width


def ladder_points() -> list[tuple[int, float]]:
    runs = json.loads(LADDER_RESULTS.read_text())["runs"]
    points = sorted(
        (run["metrics"]["parameters"], run["metrics"]["steady_tokens_per_second"]) for run in runs
    )
    assert len(points) >= 2, "the ladder needs at least two sizes"
    return points


def tokens_per_second(parameters: int, points: list[tuple[int, float]]) -> float:
    """Log-log interpolation inside the ladder; the smallest model's rate below it; 1/parameters above it."""
    smallest, largest = points[0], points[-1]
    if parameters <= smallest[0]:
        return smallest[1]
    if parameters > largest[0]:
        return largest[1] * largest[0] / parameters
    for (low, low_rate), (high, high_rate) in itertools.pairwise(points):
        if low <= parameters <= high:
            share = (math.log(parameters) - math.log(low)) / (math.log(high) - math.log(low))
            return math.exp(math.log(low_rate) + share * (math.log(high_rate) - math.log(low_rate)))
    raise AssertionError(f"{parameters} parameters fell through a sorted ladder")


def kept_cells(
    budget: float, sizes: list[int], tokens_min: float, tokens_max: float
) -> list[tuple[int, float]]:
    cells = [(size, budget / (FLOPS_PER_PARAMETER_TOKEN * size)) for size in sizes]
    return [(size, tokens) for size, tokens in cells if tokens_min <= tokens <= tokens_max]


def timed(label: str, size: int, tokens: float, copies: int, points: list[tuple[int, float]]) -> dict:
    rate = tokens_per_second(size, points)
    return {
        "label": label,
        "parameters": size,
        "tokens": tokens,
        "copies": copies,
        "tokens_per_second": rate,
        "hours_each": tokens / rate / SECONDS_PER_HOUR,
        "hours": copies * tokens / rate / SECONDS_PER_HOUR,
    }


def verify(params: dict, sizes: list[int], points: list[tuple[int, float]]) -> list[str]:
    assert parameters_of(128, 4) == 854_272, "the family formula must give the lab baseline"
    assert sizes == params["expected_sizes"], "the family formula must give the survey's eight sizes"
    grid = params["isoflop"]
    counts = [len(kept_cells(b, sizes, grid["tokens_min"], grid["tokens_max"])) for b in grid["budgets"]]
    assert counts == grid["expected_cells_per_budget"], f"cells kept per budget are {counts}"
    for size, rate in points:
        returned = tokens_per_second(size, points)
        assert abs(returned / rate - 1) < 1e-9, "interpolation must return the measured points"
    middle = round(math.sqrt(points[0][0] * points[1][0]))
    expected = math.sqrt(points[0][1] * points[1][1])
    assert abs(tokens_per_second(middle, points) / expected - 1) < 1e-3, (
        "log-log midpoint is the geometric mean"
    )
    assert tokens_per_second(points[0][0] // 10, points) == points[0][1], (
        "below the ladder the rate is capped"
    )
    return [
        "family_formula_gives_the_baseline_and_the_survey_sizes",
        "cell_rule_keeps_the_number_of_cells_the_survey_states",
        "interpolation_returns_measured_points_and_geometric_midpoints",
    ]


def isoflop_rows(params: dict, sizes: list[int], points: list[tuple[int, float]]) -> list[dict]:
    grid = params["isoflop"]
    rows = []
    for budget in grid["budgets"]:
        copies = 1 + (grid["extra_seeds"] if budget in grid["budgets_with_extra_seeds"] else 0)
        for size, tokens in kept_cells(budget, sizes, grid["tokens_min"], grid["tokens_max"]):
            rows.append(timed(f"C={budget:.0e}", size, tokens, copies, points))
    sweep_cells = kept_cells(grid["sweep_budget"], sizes, grid["tokens_min"], grid["tokens_max"])
    assert len(sweep_cells) >= grid["sweep_sizes"], "the learning-rate sweep needs that many kept sizes"
    skipped = (len(sweep_cells) - grid["sweep_sizes"]) // 2
    for size, tokens in sweep_cells[skipped : skipped + grid["sweep_sizes"]]:
        rows.append(timed("learning-rate sweep", size, tokens, grid["sweep_rates"], points))
    return rows


def noise_rows(params: dict, sizes: list[int], points: list[tuple[int, float]]) -> list[dict]:
    grid = params["isoflop"]
    return [
        timed(f"C={budget:.0e}", size, tokens, 1, points)
        for budget in params["noise_budgets"]
        for size, tokens in kept_cells(budget, sizes, grid["tokens_min"], grid["tokens_max"])
    ]


def summary(rows: list[dict], overhead: float, corpus_bytes: int) -> dict:
    worst = max(rows, key=lambda row: row["hours_each"])
    return {
        "runs": sum(row["copies"] for row in rows),
        "tokens": sum(row["copies"] * row["tokens"] for row in rows),
        "training_hours": sum(row["hours"] for row in rows),
        "hours_with_evaluation": (1 + overhead) * sum(row["hours"] for row in rows),
        "longest_run_hours": worst["hours_each"],
        "longest_run_parameters": worst["parameters"],
        "longest_run_tokens": worst["tokens"],
        "cells_needing_more_bytes_than_the_corpus": sum(1 for row in rows if row["tokens"] > corpus_bytes),
        "largest_run_tokens": max(row["tokens"] for row in rows),
        "cells": len(rows),
    }


def main(input_path: str, output_path: str) -> int:
    params = json.loads(Path(input_path).read_text())["params"]
    points = ladder_points()
    sizes = [parameters_of(width, layers) for width, layers in params["family"]]
    checks = verify(params, sizes, points)
    experiments = {
        "scale-isoflop-byte-grid": isoflop_rows(params, sizes, points),
        "scale-noise-shifts-optimal-ratio": noise_rows(params, sizes, points),
        "scale-heldout-compute-extrapolation": [
            timed("held out", size, tokens, 1, points) for size, tokens in params["heldout_runs"]
        ],
        "scale-metric-induced-emergence": [
            timed("fixed tokens", size, params["emergence_tokens"], 1, points)
            for size in sizes[: params["emergence_sizes"]]
        ],
    }
    overhead, corpus = params["evaluation_overhead"], params["corpus_bytes"]
    report = {
        "self_checks": checks,
        "ladder": points,
        "flops_per_second_at_ladder_points": [FLOPS_PER_PARAMETER_TOKEN * n * rate for n, rate in points],
        "experiments": {
            name: {"summary": summary(rows, overhead, corpus), "rows": rows}
            for name, rows in experiments.items()
        },
    }
    Path(output_path).write_text(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
