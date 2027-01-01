"""Turns a game that a model got wrong into an example that shows how to recover.

A model plays a crafting game: it looks recipes up, crafts parts, then the item asked for. Code replays its
calls and finds each mistake, such as crafting something before its parts are there. From that point a
perfect player, which is only code, finishes the game. The example holds what the model did, its mistake
included, then the right calls. A version trained on it reads everything and learns only the right calls.

It follows `studies/corrected-games/corrections.py`, whose result was measured, except in one point that was
not: a mistake that ended the real game is never corrected, because no real game goes on after it."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass

from studio.games import opening, player, rules

Turn = tuple[str, str]

INVALID = "invalid"
REFUSED = "refused"
TOO_EARLY = "finished too early"
SPENT = "spent what it needed"
FINISH = {"tool": "finish", "arguments": {"message": "done"}}


@dataclass(frozen=True, kw_only=True)
class Mistake:
    """The game at the moment when the right calls take over. `at` turns came before. A call that the game
    refused is one of them, because it changed nothing. A call that ruined the game isn't."""

    kind: str
    at: int
    stock: dict[str, int]
    known: frozenset[str]
    message: str


def perfect_calls_from(book: dict, task: dict, stock: dict[str, int], known: frozenset[str]) -> list[dict]:
    """The rest of a game played perfectly. It looks up only the recipes that it needs and that weren't read
    yet. When the game can't be won any more, `rules.solve` fails."""
    gained = {item: stock.get(item, 0) - task["stock"].get(item, 0) for item in task["wanted"]}
    left = {item: number - gained[item] for item, number in task["wanted"].items() if gained[item] < number}
    if not left:
        return [FINISH]
    calls = rules.solve(book, {"id": task["id"], "wanted": left, "stock": stock})
    crafts = [call for call in calls if call["tool"] == "craft"]
    items = dict.fromkeys(craft["arguments"]["item"] for craft in crafts)
    unread = [item for item in items if item not in known]
    looks = [
        {"tool": "get_info", "arguments": {"items": unread[at : at + rules.MOST_LOOKED_UP]}}
        for at in range(0, len(unread), rules.MOST_LOOKED_UP)
    ]
    return [*looks, *crafts, FINISH]


def can_win(book: dict, task: dict, stock: dict[str, int]) -> bool:
    try:
        perfect_calls_from(book, task, stock, frozenset(book))
    except AssertionError:
        return False
    return True


def find_mistakes(book: dict, task: dict, calls: list[str]) -> tuple[list[Mistake], list[Turn]]:
    """Every mistake of a saved game, and its turns: what the game said, then what the model replied. It stops
    at the first call after which the game is over or can't be won."""
    game, message = rules.Game(book, task), opening.first_message(task)
    known: set[str] = set()
    mistakes: list[Mistake] = []
    turns: list[Turn] = []

    def add(kind: str, at: int, stock: dict[str, int], heard: str) -> None:
        mistakes.append(Mistake(kind=kind, at=at, stock=stock, known=frozenset(known), message=heard))

    for place, text in enumerate(calls):
        before = dict(game.stock)
        try:
            call = rules.read_call(text)
        except rules.NotACall as problem:
            turns.append((message, text))
            message = str(problem)
            add(INVALID, place + 1, before, message)
            continue
        if call["tool"] == "get_info":
            known.update(call["arguments"]["items"])
        reply, refused = game.play(call)
        if call["tool"] == "finish" and not game.won():
            add(TOO_EARLY, place, before, message)
            break
        if call["tool"] == "craft" and not refused and not can_win(book, task, game.stock):
            add(SPENT, place, before, message)
            break
        turns.append((message, text))
        message = reply
        if refused:
            add(REFUSED, place + 1, before, message)
        if game.finished:
            break
    return mistakes, turns


def recover(book: dict, task: dict, mistake: Mistake, turns: list[Turn]) -> list[Turn] | None:
    """The right turns after a mistake, or nothing when the limits of the game leave no room for them."""
    game, message, right = rules.Game(book, task), mistake.message, []
    game.stock = dict(mistake.stock)
    for call in perfect_calls_from(book, task, mistake.stock, mistake.known):
        right.append((message, json.dumps(call)))
        message, refused = game.play(call)
        assert not refused, f"{task['id']}: the perfect player was refused: {message}"
    assert game.won(), f"{task['id']}: the perfect player wins"
    length = sum(len(heard) + len(text) for heard, text in [*turns[: mistake.at], *right])
    fits = mistake.at + len(right) <= rules.MOST_TURNS and length <= player.MOST_SAID_CHARS
    return right if fits else None


def corrected(book: dict, task: dict, calls: list[str]) -> dict | None:
    """One example for a game with a mistake, or nothing when there is none that can be corrected. With
    several mistakes one is drawn, always the same for the same game. `learned` gives the places in `history`
    of the calls to learn, besides `answer`."""
    mistakes, turns = find_mistakes(book, task, calls)
    before_the_end = [one for one in mistakes if one.at < len(calls)]
    found = [(one, right) for one in before_the_end if (right := recover(book, task, one, turns)) is not None]
    if not found:
        return None
    mistake, right = random.Random(task["id"]).choice(found)
    return {**example([*opening.solved(), *turns[: mistake.at]], right), "mistake": mistake.kind}


def perfect(book: dict, task: dict) -> dict:
    """A game won by the perfect player, read after the same solved games as a corrected one."""
    return example(list(opening.solved()), opening.perfect(book, task))


def example(shown: list[Turn], right: list[Turn]) -> dict:
    """`shown` is read and never learned, and every call of `right` is learned."""
    *before, (question, answer) = [*shown, *right]
    return {
        "history": [
            {"role": role, "content": text}
            for turn in before
            for role, text in zip(("user", "assistant"), turn, strict=True)
        ],
        "learned": [2 * place + 1 for place in range(len(shown), len(before))],
        "question": question,
        "answer": answer,
    }
