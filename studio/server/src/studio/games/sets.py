"""Three sets of games that never share a recipe tree: those a version learned, those it plays to find its
mistakes, and those that compare it with the next version. Names don't count, since they are drawn again for
each game: two games are the same when their trees are."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from functools import lru_cache

from studio.errors import Refused
from studio.games import worlds
from studio.limits import HELD_OUT_GAMES, MAX_ROUNDS, MISTAKE_GAMES

LEARNABLE = ((20, 3000), (22, 60), (23, 100))
HELD_OUT_SEED, PLAYED_SEED, PERFECT_SEED = 3000, 1000, 2000
HELD_OUT_DEPTHS = (3, 4)
PLAYED_DEPTH = 4
SPARE = 1.5
NAMED = re.compile(r"invented-(\d+)-(\d+)")
CROSSED = (
    "The games to learn, the games to play and the games of the comparison share {count} recipe trees. "
    "Nothing was trained."
)
UNKNOWN = (
    "The games that this version learned can't be told apart from new ones, so its mistakes can't be used."
)


def tree(game: dict) -> str:
    """The recipes under each item asked for, with their amounts and without any name."""

    def under(item: str) -> list:
        made = game["book"].get(item)
        if made is None:
            return []
        return [made["makes"], sorted([amount, under(part)] for part, amount in made["from"].items())]

    return json.dumps([[number, under(item)] for item, number in game["task"]["wanted"].items()])


def trees(games: Iterable[dict]) -> frozenset[str]:
    return frozenset(tree(game) for game in games)


def named(names: Iterable[str]) -> tuple[dict, ...]:
    """The games behind the names that the examples of a version keep."""
    wanted: dict[int, set[int]] = {}
    for name in names:
        found = NAMED.fullmatch(name)
        if found is None:
            raise Refused(UNKNOWN)
        wanted.setdefault(int(found[1]), set()).add(int(found[2]))
    return tuple(
        game
        for seed, places in wanted.items()
        for at, game in enumerate(worlds.batch(seed, max(places) + 1))
        if at in places
    )


def _drawn(
    seed: int, count: int, *, depths: Sequence[int], away_from: frozenset[str], what: str
) -> tuple[dict, ...]:
    asked = round(count * len(worlds.DEPTHS) / len(depths) * SPARE)
    asked += -asked % len(worlds.DEPTHS)
    found = [
        game
        for game in worlds.batch(seed, asked)
        if game["task"]["depth"] in depths and tree(game) not in away_from
    ][:count]
    assert len(found) == count, f"{len(found)} {what} out of {count}"
    return tuple(found)


@lru_cache(maxsize=1)
def held_out() -> tuple[dict, ...]:
    """Always the same games, so that every version of a use case is compared on them. None can be learned."""
    learnable = frozenset().union(*(trees(worlds.batch(seed, count)) for seed, count in LEARNABLE))
    return _drawn(
        HELD_OUT_SEED, HELD_OUT_GAMES, depths=HELD_OUT_DEPTHS, away_from=learnable, what="held-out games"
    )


def played(turn: int, learned: frozenset[str]) -> tuple[dict, ...]:
    """The games in which a version looks for its mistakes. `turn` counts the versions of its line that
    already learned from theirs."""
    assert 0 <= turn < MAX_ROUNDS, f"turn {turn}"
    return _drawn(
        PLAYED_SEED + turn,
        MISTAKE_GAMES,
        depths=(PLAYED_DEPTH,),
        away_from=learned | trees(held_out()),
        what="games to play",
    )


def perfect(turn: int, count: int, *, away_from: frozenset[str]) -> tuple[dict, ...]:
    """Games of every depth for the perfect player, away from those played and those of the comparison."""
    assert 0 <= turn < MAX_ROUNDS, f"turn {turn}"
    return _drawn(PERFECT_SEED + turn, count, depths=worlds.DEPTHS, away_from=away_from, what="perfect games")


def refuse_crossing(*, learned: Iterable[dict], played: Iterable[dict], test: Iterable[dict]) -> None:
    """The last word before anything is paid. The games are told apart here again, however they were drawn."""
    sets = [trees(games) for games in (learned, played, test)]
    shared = (sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2])
    if shared:
        raise Refused(CROSSED.format(count=len(shared)))
