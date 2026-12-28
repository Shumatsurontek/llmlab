"""What a model reads before its first turn: the rules, then two games already won, made of items that no
other game has. A version learns and plays after this same text."""

from __future__ import annotations

import json
from functools import lru_cache

from studio.games import rules

RULES = """You craft items in a game. Reply with one tool call in JSON and nothing else: {"tool": name, "arguments": {...}}
- get_info(items): the recipe of each item, and how many you hold
- craft(item, count, ingredients): crafts one item. The recipe "2 a + 1 b -> 4 c" makes 4 c at a time, so count must be a multiple of 4, and ingredients are the totals for that count: for 8 c, 4 a and 2 b
- view_inventory(): what you hold
- finish(message): ends the task. Only what you gained since the start counts, not what you already held.
Look the recipes up first, down to items that you hold. Craft the intermediate items before the target. Call finish as soon as the target is made."""  # noqa: E501

BOOK = {
    "z1_plate": {"makes": 1, "from": {"z1_ore": 2}},
    "z1_gear": {"makes": 1, "from": {"z1_plate": 2, "z4_ore": 1}},
    "z7_thread": {"makes": 4, "from": {"raw_z7": 2}},
    "z7_rope": {"makes": 2, "from": {"z7_thread": 3, "raw_z9": 1}},
}
SOLVED = (
    {
        "id": "example 1",
        "goal": "Craft the following items: 1x z1_gear",
        "wanted": {"z1_gear": 1},
        "stock": {"z1_ore": 9, "z4_ore": 3},
        "depth": 2,
    },
    {
        "id": "example 2",
        "goal": "Craft the following items: 3x z7_rope",
        "wanted": {"z7_rope": 3},
        "stock": {"raw_z7": 8, "raw_z9": 5},
        "depth": 2,
    },
)
GRAMMAR = r"""
root ::= info | craft | view | finish
info ::= "{\"tool\": \"get_info\", \"arguments\": {\"items\": [" name (", " name){0,7} "]}}"
craft ::= "{\"tool\": \"craft\", \"arguments\": {\"item\": " name ", \"count\": " number ", \"ingredients\": {" pair (", " pair){0,5} "}}}"
view ::= "{\"tool\": \"view_inventory\", \"arguments\": {}}"
finish ::= "{\"tool\": \"finish\", \"arguments\": {\"message\": \"" [a-zA-Z0-9 _.,]{1,60} "\"}}"
pair ::= name ": " number
name ::= "\"" [a-z0-9_]{1,24} "\""
number ::= [1-9] [0-9]{0,3}
"""  # noqa: E501


def first_message(task: dict) -> str:
    return f"{task['goal']}\nInventory: {json.dumps(task['stock'])}"


def perfect(book: dict[str, dict], task: dict) -> tuple[tuple[str, str], ...]:
    """Each message of the game with the call of a perfect player, up to the end of the game."""
    game, message, turns = rules.Game(book, task), first_message(task), []
    for call in rules.solve(book, task):
        turns.append((message, json.dumps(call)))
        message, refused = game.play(call)
        assert not refused, f"{task['id']}: {message}"
    assert game.won(), f"{task['id']}: a perfect game is won"
    return tuple(turns)


@lru_cache(maxsize=1)
def solved() -> tuple[tuple[str, str], ...]:
    return tuple(turn for task in SOLVED for turn in perfect(BOOK, task))
