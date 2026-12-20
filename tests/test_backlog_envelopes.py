from __future__ import annotations

import pytest

from tools.backlog_envelopes import (
    ABOVE,
    BELOW,
    INSIDE,
    envelope_row,
    ladder_points,
    render,
    tokens_per_second,
)

POINTS = [(1_000_000, 400_000.0), (4_000_000, 100_000.0), (16_000_000, 25_000.0)]


def experiment(**changes) -> dict:
    return {
        "id": "x-y",
        "tier": 0,
        "parameters": 4_000_000,
        "tokens": 360_000_000,
        "wall_hours": 1.0,
    } | changes


def test_ladder_points_are_sorted_by_size_whatever_the_run_order():
    payload = {
        "runs": [
            {"metrics": {"parameters": 5, "steady_tokens_per_second": 10.0}},
            {"metrics": {"parameters": 2, "steady_tokens_per_second": 30.0}},
        ]
    }
    assert ladder_points(payload) == [(2, 30.0), (5, 10.0)]


def test_rate_at_a_measured_size_is_the_measurement():
    for parameters, rate in POINTS:
        assert tokens_per_second(parameters, POINTS) == (pytest.approx(rate), INSIDE)


def test_rate_between_two_sizes_is_the_closed_form_log_log_interpolation():
    rate, basis = tokens_per_second(2_000_000, POINTS)
    assert rate == pytest.approx(200_000.0), "geometric midpoint of sizes gives the geometric mean of rates"
    assert basis == INSIDE


def test_rate_below_the_ladder_is_not_extrapolated_upward():
    assert tokens_per_second(10_000, POINTS) == (400_000.0, BELOW)


def test_rate_above_the_ladder_scales_as_one_over_parameters_and_says_so():
    rate, basis = tokens_per_second(32_000_000, POINTS)
    assert rate == pytest.approx(12_500.0)
    assert basis == ABOVE


def test_row_derives_hours_from_tokens_and_flags_a_backlog_off_by_more_than_two():
    agreeing = envelope_row(experiment(), POINTS)
    assert agreeing["ladder_hours"] == pytest.approx(1.0)
    assert agreeing["flag"] == ""
    assert "5.0x" in envelope_row(experiment(wall_hours=5.0), POINTS)["flag"]
    assert "0.2x" in envelope_row(experiment(wall_hours=0.2), POINTS)["flag"]


def test_experiment_without_training_tokens_gets_no_derived_estimate():
    row = envelope_row(experiment(parameters=0, tokens=0), POINTS)
    assert row["ladder_hours"] is None
    assert row["basis"] == "no training tokens"


def test_paid_tier_gets_no_estimate_because_the_ladder_measures_this_machine_only():
    row = envelope_row(experiment(tier=1), POINTS)
    assert row["ladder_hours"] is None
    assert row["basis"] == "not this machine"


def test_render_totals_only_tier_zero_and_counts_disagreements():
    rows = [
        envelope_row(experiment(), POINTS) | {"axis": "a"},
        envelope_row(experiment(id="x-z", wall_hours=5.0), POINTS) | {"axis": "a"},
        envelope_row(experiment(id="x-paid", tier=1, wall_hours=50.0), POINTS) | {"axis": "b"},
    ]
    summary = render(rows)[-1]
    assert summary.startswith("tier 0: 2 experiments, 6.0 h in the backlogs")
    assert "against 2.0 h from the ladder" in summary
    assert "1 disagree" in summary
