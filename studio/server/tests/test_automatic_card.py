"""The card that the studio takes by itself at Modal, and the promise that it can't change once approved."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from studio.errors import Refused
from studio.settings import STARTING_SETTINGS, TrainSettings, recipe, saved

from studio import catalogue, engine, estimate

ROWS = [{"question": "Hello there", "answer": "👋"}] * 200
RENTED = STARTING_SETTINGS.model_copy(update={"gpu": catalogue.USUAL_CARD, "batch_size": 16})


def plans(connection, **settings) -> dict[str, dict]:
    earlier = estimate.past(connection)
    return {
        card.id: estimate.plan(
            earlier,
            model=catalogue.DEFAULT_MODEL,
            settings=RENTED.model_copy(update={"gpu": card.id, **settings}),
            rows=ROWS,
            system="",
            scoring=estimate.Span.exactly(300),
        )
        for card in catalogue.CARDS
    }


def with_tried(monkeypatch, *names: str) -> None:
    cards = tuple(replace(card, tried=card.id in names) for card in catalogue.CARDS)
    monkeypatch.setattr(catalogue, "CARDS", cards)


def to_price(studio, **settings) -> tuple[str, dict]:
    pipeline_id = studio.create(auto_card=True, **settings)
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    return pipeline_id, studio.step(pipeline_id, "price")["outputs"]


def test_automatic_is_the_usual_value_and_takes_the_only_measured_card(connection):
    assert STARTING_SETTINGS.auto_card
    assert [card.id for card in catalogue.CARDS if card.tried] == ["L4"]
    found = plans(connection)
    cheaper = {**found, "A10": {**found["A10"], "expected_usd": 0.0001}}
    assert estimate.automatic(cheaper) == "L4", "a card that nobody measured is only a guess"


def test_automatic_takes_the_cheapest_measured_card(connection, monkeypatch):
    with_tried(monkeypatch, "L4", "A10", "H100")
    found = plans(connection)
    prices = {name: found[name]["expected_usd"] for name in ("L4", "A10", "H100")}
    assert estimate.automatic(found) == min(prices, key=prices.get)


@pytest.mark.parametrize("lack", [{"lacks_memory": "This needs more"}, {"fits": False}, {"reaches_step": 1}])
def test_automatic_leaves_a_cheaper_card_without_the_memory_or_the_time(connection, monkeypatch, lack):
    with_tried(monkeypatch, "L4", "L40S")
    found = plans(connection)
    found["L4"] |= {"expected_usd": 0.0001, **lack}
    assert estimate.automatic(found) == "L40S"


def test_a_run_of_the_same_kind_measures_a_card(connection):
    found = plans(connection)
    found["A10"] |= {"measured": True, "expected_usd": 0.0001}
    assert estimate.automatic(found) == "A10"


def test_when_no_card_can_the_usual_one_says_why(studio, monkeypatch):
    monkeypatch.setattr(estimate, "_lacks_memory", lambda machine, needed: f"{machine.name} is too small")
    pipeline_id, plan = to_price(studio)
    assert plan["settings"]["gpu"] == catalogue.USUAL_CARD
    assert plan["refusal"] == "Modal, L4 is too small"
    with pytest.raises(Refused, match="too small"):
        studio.approve_price(pipeline_id)


def test_the_price_names_the_card_and_the_job_uses_it(studio):
    pipeline_id, plan = to_price(studio)
    assert (plan["settings"]["gpu"], plan["settings"]["auto_card"]) == ("L4", True)
    assert plan["jobs"][0]["gpu"] == "L4"
    offered = {place["gpu"]: place["settings"]["auto_card"] for place in plan["places"]}
    assert [gpu for gpu, automatic in offered.items() if automatic] == ["L4"], "a card that is picked stays"
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    row = studio.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND name = 'train'", (pipeline_id,)
    ).fetchone()
    assert json.loads(row["job"])["job"]["gpu"] == "L4"


def test_a_card_that_changed_since_the_page_was_read_is_refused(studio, monkeypatch):
    pipeline_id, _ = to_price(studio)
    monkeypatch.setattr(estimate, "automatic", lambda _: "A10")
    with pytest.raises(Refused, match="now takes the A10, not the L4"):
        studio.approve_price(pipeline_id)
    assert studio.ledger() == []
    assert studio.pipeline(pipeline_id)["status"] == "waiting"


def test_an_approved_card_never_changes(studio, monkeypatch):
    pipeline_id, plan = to_price(studio)
    studio.approve_price(pipeline_id)
    monkeypatch.setattr(estimate, "automatic", lambda _: "H100")
    assert studio.advance(pipeline_id) == "done"
    approved = studio.step(pipeline_id, "price")["outputs"]
    assert approved["settings"]["gpu"] == plan["settings"]["gpu"] == "L4"
    assert approved["worst_usd"] == plan["worst_usd"]


def test_a_picked_card_is_kept_and_this_mac_stays_this_mac(studio):
    _, plan = to_price(studio, gpu="mac")
    assert plan["settings"]["gpu"] == "mac"
    pipeline_id = studio.create(auto_card=False, gpu="A10", examples=0)
    studio.advance(pipeline_id)
    assert studio.step(pipeline_id, "price")["outputs"]["settings"]["gpu"] == "A10"


def test_a_run_from_before_reads_as_a_card_that_a_person_picked():
    old = {name: value for name, value in RENTED.model_dump().items() if name != "auto_card"}
    assert saved(json.dumps(old))["auto_card"] is False


def test_the_automatic_card_is_no_part_of_a_recipe():
    picked = RENTED.model_copy(update={"auto_card": False})
    assert recipe(RENTED.model_dump()) == recipe(picked.model_dump())
    assert TrainSettings.model_validate({**RENTED.model_dump(), "auto_card": "true"}) == RENTED


def test_each_method_marks_one_card_as_the_automatic_one(connection):
    ideas = estimate.typical(
        estimate.past(connection), model=catalogue.DEFAULT_MODEL, examples=200, settings=RENTED, system=""
    )
    marked = [(idea["method"], idea["gpu"]) for idea in ideas if idea["automatic"]]
    assert marked == [(method.id, "L4") for method in catalogue.METHODS]


@pytest.mark.parametrize("change", ["the time", "the card's price"])
def test_a_price_that_rises_after_the_click_sends_nothing_and_asks_again(studio, monkeypatch, change):
    pipeline_id, plan = to_price(studio)
    studio.approve_price(pipeline_id)
    if change == "the time":
        monkeypatch.setattr(estimate, "SAFETY_FACTOR", estimate.SAFETY_FACTOR * 40)
    else:
        dearer = tuple(replace(gpu, usd_per_second=gpu.usd_per_second * 2) for gpu in catalogue.GPUS)
        monkeypatch.setattr(catalogue, "GPUS", dearer)
    assert studio.advance(pipeline_id) == "waiting"
    asked = studio.step(pipeline_id, "price")
    assert asked["status"] == "waiting" and asked["outputs"]["no_longer_usd"] == plan["worst_usd"]
    assert asked["outputs"]["worst_usd"] > plan["worst_usd"]
    assert studio.ledger() == [], "nothing is reserved, so nothing was sent"
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    held = sum(entry["reserved_usd"] for entry in studio.ledger())
    assert held <= asked["outputs"]["worst_usd"] + 1e-3


@pytest.mark.parametrize("later", ["the card", "the limit", "the price"])
def test_nothing_that_changes_after_the_price_step_reaches_the_job(studio, monkeypatch, later):
    pipeline_id, plan = to_price(studio, most_minutes=120)
    studio.approve_price(pipeline_id)
    engine._run_step(studio.connection, studio.paths, studio.trainer, studio.pipeline(pipeline_id), "price")
    assert studio.step(pipeline_id, "price")["status"] == "done"
    if later == "the card":
        monkeypatch.setattr(estimate, "automatic", lambda _: "H100")
    elif later == "the limit":
        monkeypatch.setattr(estimate, "TRAIN_MIN_SECONDS", 7200)
    else:
        monkeypatch.setattr(estimate, "SAFETY_FACTOR", 100)
    assert studio.advance(pipeline_id) == "done"
    row = studio.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND name = 'train'", (pipeline_id,)
    ).fetchone()
    sent, agreed = json.loads(row["job"])["job"], plan["jobs"][0]
    assert (sent["gpu"], sent["max_seconds"]) == (agreed["gpu"], agreed["max_seconds"])
