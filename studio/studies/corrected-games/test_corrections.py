"""A game with a mistake becomes an example that recovers from it. No model is needed."""

from __future__ import annotations

import json

import corrections
import pytest
from studio.games import opening, player, rules, worlds

BOOK = {
    "gear": {"makes": 1, "from": {"plate": 2}},
    "plate": {"makes": 1, "from": {"ore": 1}},
    "ring": {"makes": 1, "from": {"ore": 3}},
}
TASK = {
    "id": "one gear",
    "goal": "Craft the following items: 1x gear",
    "wanted": {"gear": 1},
    "stock": {"ore": 4},
    "depth": 2,
}


def craft(item: str, count: int, **ingredients: int) -> str:
    return json.dumps(
        {"tool": "craft", "arguments": {"item": item, "count": count, "ingredients": ingredients}}
    )


LOOK = json.dumps({"tool": "get_info", "arguments": {"items": ["gear", "plate"]}})
GEAR_TOO_SOON = craft("gear", 1, plate=2)
DONE = json.dumps(corrections.FINISH)


def said_by_the_model(example: dict) -> list[str]:
    """The calls of this game alone, without the solved games shown before it."""
    calls = [turn["content"] for turn in example["history"] if turn["role"] == "assistant"]
    return [*calls[len(opening.solved()) :], example["answer"]]


def learned(example: dict) -> list[str]:
    return [*(example["history"][place]["content"] for place in example["learned"]), example["answer"]]


def wins(book: dict, task: dict, calls: list[str]) -> bool:
    game = rules.Game(book, task)
    for call in calls:
        game.play(rules.read_call(call))
    return game.won()


def test_a_refused_craft_is_read_and_only_the_way_out_is_learned():
    example = corrections.corrected(BOOK, TASK, [LOOK, *[GEAR_TOO_SOON] * 4])
    right = [craft("plate", 2, ore=2), GEAR_TOO_SOON, DONE]
    assert example["mistake"] == corrections.REFUSED
    assert learned(example) == right
    assert said_by_the_model(example)[: -len(right)] in [
        [LOOK, *[GEAR_TOO_SOON] * times] for times in range(1, 5)
    ]


def test_the_first_learned_call_answers_the_refusal():
    example = corrections.corrected(BOOK, TASK, [LOOK, *[GEAR_TOO_SOON] * 4])
    heard = example["history"][example["learned"][0] - 1]["content"]
    assert heard == "Error: not enough in the inventory: plate: need 2, have 0"


def test_a_recipe_already_read_is_not_looked_up_again():
    assert LOOK not in learned(corrections.corrected(BOOK, TASK, [LOOK, GEAR_TOO_SOON]))
    looks = [json.loads(call) for call in learned(corrections.corrected(BOOK, TASK, [GEAR_TOO_SOON]))[:1]]
    assert [look["tool"] for look in looks] == ["get_info"], "nothing was read, so it looks first"


@pytest.mark.parametrize(
    ("calls", "kind"),
    [
        ([LOOK, "I craft a gear"], corrections.INVALID),
        ([LOOK, DONE], corrections.TOO_EARLY),
        ([LOOK, craft("ring", 1, ore=3)], corrections.SPENT),
    ],
)
def test_each_other_mistake_is_found(calls, kind):
    assert corrections.corrected(BOOK, TASK, calls)["mistake"] == kind


@pytest.mark.parametrize("ruin", [DONE, craft("ring", 1, ore=3)])
def test_a_call_that_ruins_the_game_is_never_shown(ruin):
    assert ruin not in said_by_the_model(corrections.corrected(BOOK, TASK, [LOOK, ruin]))[:2]


def test_a_perfect_game_has_nothing_to_correct():
    assert corrections.corrected(BOOK, TASK, [call for _, call in opening.perfect(BOOK, TASK)]) is None


def test_no_example_when_too_few_turns_are_left():
    view = json.dumps({"tool": "view_inventory", "arguments": {}})
    late = [LOOK, *[view, LOOK] * (rules.MOST_TURNS // 2 - 2), GEAR_TOO_SOON]
    assert corrections.corrected(BOOK, TASK, late) is None


def test_the_same_game_always_gives_the_same_example():
    calls = [LOOK, *[GEAR_TOO_SOON] * 4]
    assert corrections.corrected(BOOK, TASK, calls) == corrections.corrected(BOOK, TASK, calls)


def test_every_corrected_game_is_won():
    """On made-up games, with one craft tried before its parts are there."""
    corrected = 0
    for game in worlds.batch(7, 200):
        book, task = game["book"], game["task"]
        calls = [call for _, call in opening.perfect(book, task)]
        crafts = [at for at, call in enumerate(calls) if json.loads(call)["tool"] == "craft"]
        if len(crafts) < 2:
            continue
        too_soon = [*calls[: crafts[0]], *[calls[crafts[-1]]] * rules.MOST_SAME_IN_A_ROW]
        assert not player.outcome(book, task, too_soon).won
        example = corrections.corrected(book, task, too_soon)
        if example is None:
            continue
        assert wins(book, task, said_by_the_model(example))
        corrected += 1
    assert corrected > 100
