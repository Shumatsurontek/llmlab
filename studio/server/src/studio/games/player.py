"""Plays one game with a model, turn by turn, and reads how a saved game ended."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from studio.games import rules
from studio.games.opening import first_message

MOST_SAID_CHARS = 9000
ENDED = "Ended the game without the item"
INVALID = "Wrote no valid call three times in a row"
LOOP = "Repeated the same call"
OUT_OF_TURNS = f"Not done after {rules.MOST_TURNS} turns"
TOO_LONG = "The game became too long to go on"


@dataclass(frozen=True, kw_only=True)
class Outcome:
    won: bool
    why: str


def _over(game: rules.Game, calls: list[str], *, invalid: int, said: int) -> str | None:
    """Why this game stops here, empty when it is won, or nothing while it goes on."""
    if game.finished:
        return "" if game.won() else ENDED
    if invalid == rules.MOST_INVALID_IN_A_ROW:
        return INVALID
    last = calls[-rules.MOST_SAME_IN_A_ROW :]
    if len(last) == rules.MOST_SAME_IN_A_ROW and len(set(last)) == 1:
        return LOOP
    if len(calls) == rules.MOST_TURNS:
        return OUT_OF_TURNS
    return TOO_LONG if said > MOST_SAID_CHARS else None


def play(answer: Callable[[list[dict], str], str], book: dict[str, dict], task: dict) -> list[str]:
    """The calls of a whole game. `answer` gets what was said in it so far, then the last message."""
    game, message = rules.Game(book, task), first_message(task)
    history: list[dict] = []
    calls: list[str] = []
    invalid = said = 0
    for _ in range(rules.MOST_TURNS):
        text = answer(history, message)
        calls.append(text)
        reply, invalid = _turn(game, text, invalid)
        said += len(text) + len(reply)
        if _over(game, calls, invalid=invalid, said=said) is not None:
            return calls
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": text}]
        message = reply
    raise AssertionError(f"{task['id']}: a game ends within {rules.MOST_TURNS} turns")


def _turn(game: rules.Game, text: str, invalid: int) -> tuple[str, int]:
    try:
        call = rules.read_call(text)
    except rules.NotACall as problem:
        return str(problem), invalid + 1
    return game.play(call)[0], 0


def outcome(book: dict[str, dict], task: dict, calls: list[str]) -> Outcome:
    """Plays saved calls again. The win comes from the rules, never from what was saved."""
    game, invalid, said = rules.Game(book, task), 0, 0
    for place, text in enumerate(calls, 1):
        reply, invalid = _turn(game, text, invalid)
        said += len(text) + len(reply)
        why = _over(game, calls[:place], invalid=invalid, said=said)
        if why is not None:
            assert place == len(calls), f"{task['id']}: calls follow the end of the game"
            return Outcome(won=not why, why=why)
    raise AssertionError(f"{task['id']}: the saved game stops before its end")
