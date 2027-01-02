"""Simulated games. The calls are made up, but the rules are the real ones: a won game is really won, and a
mistake is one that code can find and correct."""

from __future__ import annotations

import json
import random

from studio.games import opening, player, rules

GAME_SECONDS = 1.7
WINS = {"player": 0.58, "corrected": 0.92}
SLIPS = 0.12
PLAYS_LIKE = {"loses": (0.1, 0.0), "wins": (0.95, 0.0), "few": (0.78, 0.0)}
END = json.dumps({"tool": "finish", "arguments": {"message": "done"}})


def _ended(game: dict, calls: list[str]) -> bool:
    try:
        player.outcome(game["book"], game["task"], calls)
    except AssertionError:
        return False
    return True


def _too_early(game: dict, right: list[str], rng: random.Random) -> list[str]:
    return [*right[: rng.randrange(1, len(right) - 1)], END]


def _again_and_again(game: dict, right: list[str], rng: random.Random) -> list[str]:
    """It asks for the item before its parts are there, and never understands the refusal."""
    return [right[0], *[right[-2]] * rules.MOST_SAME_IN_A_ROW]


def _slips(game: dict, right: list[str]) -> list[str]:
    """One refused call, then a perfect end. A game like this is won, and still has a mistake to correct."""
    return [right[0], right[-2], *right[1:]]


def calls_of(game: dict, *, wins: float, slips: float, rng: random.Random) -> list[str]:
    right = [call for _, call in opening.perfect(game["book"], game["task"])]
    drawn = rng.random()
    if drawn >= wins:
        way = _too_early if rng.random() < 0.5 else _again_and_again
        calls = way(game, right, rng)
    else:
        calls = _slips(game, right) if rng.random() < slips else right
    return calls if _ended(game, calls) else _too_early(game, right, rng)


def play(task: dict, subject: dict, *, fault: str, seed: str, known: dict[int, list[str]]):
    """Each game that isn't known yet, with its calls. The same game always goes the same way."""
    wins, slips = PLAYS_LIKE.get(fault, (WINS[subject["skill"]], SLIPS))
    for index, game in enumerate(task["questions"]):
        if index not in known:
            yield index, game, calls_of(game, wins=wins, slips=slips, rng=random.Random(f"{seed}{index}"))
