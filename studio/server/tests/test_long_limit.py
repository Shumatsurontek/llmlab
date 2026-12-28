"""Two and three hours, at Modal only, with a highest price that says so."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from studio.errors import Refused
from studio.limits import (
    GUARD_LATE_SECONDS,
    GUARD_SPARE_SECONDS,
    SCALEDOWN_SECONDS,
    STARTUP_MAX_SECONDS,
    TRAIN_LONGEST_SECONDS,
    TRAIN_MAX_SECONDS,
    most_paid_seconds,
)
from studio.settings import STARTING_SETTINGS, TrainSettings
from studio_gpu import guard

from studio import catalogue, engine, estimate

LONG = {"question": "x" * 6000, "answer": "y" * 2000}
SHORT = {"question": "Hello there", "answer": "👋"}
MODAL_LONGEST_SECONDS = 24 * 3600


def priced(connection, rows, *, gpu="L4", **settings) -> dict:
    chosen = STARTING_SETTINGS.model_copy(update={"gpu": gpu, "batch_size": 16, "epochs": 10, **settings})
    return estimate.plan(
        estimate.past(connection),
        model=catalogue.DEFAULT_MODEL,
        settings=chosen,
        rows=rows,
        system="",
        scoring=estimate.Span.exactly(60),
    )


@pytest.mark.parametrize(("minutes", "usd"), [(90, 2.255), (120, 2.925), (180, 4.264)])
def test_the_highest_price_follows_the_time_limit(connection, minutes, usd):
    train = priced(connection, [LONG] * 2000, most_minutes=minutes)["jobs"][0]
    assert train["max_seconds"] == minutes * 60
    seconds = STARTUP_MAX_SECONDS + minutes * 60 + SCALEDOWN_SECONDS + GUARD_LATE_SECONDS
    cores, memory = 4 + 0.125, 32 + 0.5
    by_hand = seconds * (0.000206 + cores * 0.0000131 + memory * 0.00000222) * 1.12
    assert train["worst_usd"] == pytest.approx(by_hand, abs=1e-4)
    assert train["worst_usd"] == pytest.approx(usd, abs=0.001)


def test_a_longer_limit_lets_a_long_training_go_further(connection):
    reached = [priced(connection, [LONG] * 800, most_minutes=m)["reaches_step"] for m in (90, 120, 180)]
    assert 0 < reached[0] < reached[1] < reached[2]


def test_a_short_training_does_not_pay_for_three_hours(connection):
    usual, asked = (priced(connection, [SHORT] * 200, most_minutes=minutes) for minutes in (0, 180))
    assert asked["worst_usd"] == usual["worst_usd"]


def test_without_a_choice_the_studio_keeps_its_own_limit(connection):
    assert priced(connection, [LONG] * 2000)["jobs"][0]["max_seconds"] == TRAIN_MAX_SECONDS


@pytest.mark.parametrize("minutes", [121, 240, 600])
def test_more_than_three_hours_is_no_choice(minutes):
    with pytest.raises(ValidationError):
        TrainSettings.model_validate({**STARTING_SETTINGS.model_dump(), "most_minutes": minutes})


def test_this_mac_refuses_two_hours_when_the_run_is_made(studio):
    with pytest.raises(Refused, match="90 minutes at most"):
        studio.create(gpu="mac", most_minutes=120)


def test_this_mac_refuses_two_hours_at_the_price_and_offers_ninety_minutes(studio):
    pipeline_id = studio.create(examples=75, most_minutes=180)
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    plan = studio.step(pipeline_id, "price")["outputs"]
    assert plan["settings"]["most_minutes"] == 180
    here = next(place for place in plan["places"] if place["gpu"] == "mac")
    assert here["settings"]["most_minutes"] == 90
    assert not here["refusal"]
    moved = TrainSettings.model_validate({**plan["settings"], "gpu": "mac"})
    refused = engine.preview(studio.connection, studio.paths, studio.trainer, pipeline_id, moved)
    assert "90 minutes at most" in refused["refusal"]
    assert not refused["allowed"]


@pytest.mark.parametrize("gpu", ["H100", "H200"])
def test_three_hours_on_the_dearest_cards_pass_the_limit_alone(studio, gpu):
    pipeline_id = studio.create(gpu=gpu, auto_card=False, most_minutes=180, examples=75)
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    plan = studio.step(pipeline_id, "price")["outputs"]
    whole = most_paid_seconds(TRAIN_LONGEST_SECONDS) * catalogue.most_usd_per_second(
        TrainSettings.model_validate(plan["settings"])
    )
    assert whole > plan["budget_usd"]


def test_the_guard_of_the_longest_training_fits_in_modal_s_own_limit():
    longest = most_paid_seconds(TRAIN_LONGEST_SECONDS) + guard.PATIENCE_SECONDS + GUARD_SPARE_SECONDS
    assert longest < MODAL_LONGEST_SECONDS


def at_the_price(studio, **asked) -> str:
    pipeline_id = studio.create(gpu="mac", examples=75, **asked)
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    return pipeline_id


def slow_reading(monkeypatch, *, seconds_a_pass: int) -> None:
    """The real plan, with the time of a slower Mac."""
    real = estimate.plan

    def slower(*given, settings, **named):
        plan = real(*given, settings=settings, **named)
        train = plan["jobs"][0]
        train.update(expected_seconds=settings.epochs * seconds_a_pass, max_seconds=TRAIN_MAX_SECONDS)
        fits = train["expected_seconds"] <= TRAIN_MAX_SECONDS
        return {**plan, "train_seconds": train["expected_seconds"], "fits": fits}

    monkeypatch.setattr(estimate, "plan", slower)


@pytest.mark.parametrize(
    ("seconds_a_pass", "passes", "said"),
    [
        (1927, 2, "3 passes would take about 96 minutes, and a training has 90 at most here. Use 2 passes."),
        (1801, 2, "3 passes would take about 91 minutes, and a training has 90 at most here. Use 2 passes."),
        (4000, 1, "3 passes would take about 200 minutes, and a training has 90 at most here. Use 1 pass."),
        (6000, 0, "3 passes would take about 300 minutes, and a training has 90 at most here. "
                  "Use fewer examples."),
    ],
)  # fmt: skip
def test_a_training_too_long_is_refused_with_its_time_and_what_would_fit(
    studio, monkeypatch, seconds_a_pass, passes, said
):
    pipeline_id = at_the_price(studio)
    slow_reading(monkeypatch, seconds_a_pass=seconds_a_pass)
    settings = TrainSettings.model_validate(studio.step(pipeline_id, "price")["outputs"]["settings"])
    asked = settings.model_copy(update={"epochs": 3})

    def offered(epochs: int) -> dict:
        chosen = asked.model_copy(update={"epochs": epochs})
        return engine.preview(studio.connection, studio.paths, studio.trainer, pipeline_id, chosen)

    refused = offered(3)
    assert (refused["allowed"], refused["passes_that_fit"], refused["refusal"]) == (False, passes, said)
    if passes:
        assert offered(passes)["allowed"], "the number of passes it offers must be accepted"
        assert not offered(passes + 1)["allowed"], "it offers the most that fits"


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("score", "Scoring this version would take about 120 minutes, with 60 at most."),
        ("benchmark", "The benchmarks would take about 120 minutes, with 60 at most. Choose fewer."),
    ],
)
def test_scoring_that_is_too_long_never_blames_the_passes(studio, monkeypatch, kind, said):
    pipeline_id = at_the_price(studio)
    real = estimate.plan

    def long_scoring(*given, **named):
        plan = real(*given, **named)
        plan["jobs"][-1].update(kind=kind, expected_seconds=7200, max_seconds=3600)
        return {**plan, "fits": False}

    monkeypatch.setattr(estimate, "plan", long_scoring)
    settings = TrainSettings.model_validate(studio.step(pipeline_id, "price")["outputs"]["settings"])
    refused = engine.preview(studio.connection, studio.paths, studio.trainer, pipeline_id, settings)
    assert (refused["passes_that_fit"], refused["refusal"]) == (0, said)
