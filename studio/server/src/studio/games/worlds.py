"""Invented worlds for the crafting game, each won by a perfect player.

The weights below are counts from the 876 training tasks of TextCraft-Synth, depths 2 to 4, never from
its tests: nine crafts in ten make a batch, and half of the amounts are 2. `depth` is the number of recipes
between the stock and the target. The same seed gives the same games on every machine."""

from __future__ import annotations

import random
from functools import lru_cache

from studio.games import rules

MAKES = {
    1: {2: 1242, 3: 946, 4: 668},
    2: {1: 45, 2: 788, 3: 619},
    3: {1: 351, 2: 291},
    4: {1: 123, 2: 99},
}
PARTS = {1: {1: 2586, 2: 270}, 2: {2: 1419, 3: 33}, 3: {2: 282, 3: 360}, 4: {2: 93, 3: 129}}
PART_LEVELS = {
    1: {0: 1},
    2: {0: 780, 1: 2157},
    3: {0: 3, 1: 687, 2: 954},
    4: {0: 3, 1: 33, 2: 210, 3: 327},
}
AMOUNTS = {1: 4243, 2: 4037}
CRAFTS = {1: (1, 1), 2: (2, 3), 3: (3, 8), 4: (5, 18)}
DEPTHS = (1, 2, 3, 4)
WANTED = (1, 2, 3)
SHARED = 0.45
LETTERS = "bdeghjknpqrsuvwy"
KINDS = ("rod", "bar", "cell", "k", "u", "e", "mix")
MOST_TRIES = 2000
MOST_CALLS = 28
MOST_NAMES = 10_000
PLENTY = 10**6
MOST_KEPT = 4


def _pick(rng: random.Random, table: dict[int, int]) -> int:
    return rng.choices(list(table), weights=list(table.values()))[0]


class _World:
    def __init__(self, rng: random.Random, depth: int) -> None:
        self.rng = rng
        self.book: dict[str, dict] = {}
        self.level: dict[str, int] = {}
        self.taken: set[str] = set()
        self.target = self._build(depth)

    def name(self, *, raw: bool) -> str:
        rng = self.rng
        for _ in range(MOST_NAMES):
            letter, digit = rng.choice(LETTERS), rng.randrange(10)
            if raw:
                made = rng.choice((f"raw_{letter}{digit}", f"{letter}{digit}_ore"))
            else:
                made = f"{letter}{digit}_{rng.choice(KINDS)}{rng.randrange(1, 15)}"
            if made not in self.taken:
                self.taken.add(made)
                return made
        raise AssertionError(f"no free name after {MOST_NAMES} tries")

    def _build(self, at: int) -> str:
        item = self.name(raw=at == 0)
        self.level[item] = at
        if at == 0:
            return item
        rng = self.rng
        parts, size = [self._build(at - 1)], _pick(rng, PARTS[at])
        while len(parts) < size:
            low = _pick(rng, PART_LEVELS[at])
            known = [other for other in self.level if self.level[other] == low and other not in parts]
            parts.append(rng.choice(known) if known and rng.random() < SHARED else self._build(low))
        rng.shuffle(parts)
        self.book[item] = {
            "makes": _pick(rng, MAKES[at]),
            "from": {part: _pick(rng, AMOUNTS) for part in parts},
        }
        return item


def _make(rng: random.Random, name: str, depth: int) -> dict:
    least, most = CRAFTS[depth]
    for _ in range(MOST_TRIES):
        world = _World(rng, depth)
        raw = [item for item in world.level if world.level[item] == 0]
        wanted = {world.target: rng.choice(WANTED)}
        calls = rules.solve(world.book, {"id": name, "wanted": wanted, "stock": dict.fromkeys(raw, PLENTY)})
        crafts = [call["arguments"]["ingredients"] for call in calls if call["tool"] == "craft"]
        if not least <= len(crafts) <= most or len(calls) > MOST_CALLS:
            continue
        used = {item: sum(parts.get(item, 0) for parts in crafts) for item in raw}
        held = [(item, number + rng.randint(0, 2 * number)) for item, number in used.items()]
        held += [(world.name(raw=True), rng.randint(1, 9)) for _ in range(rng.randint(1, 3))]
        rng.shuffle(held)
        goal = "Craft the following items: " + ", ".join(f"{n}x {item}" for item, n in wanted.items())
        task = {"id": name, "goal": goal, "wanted": wanted, "stock": dict(held), "depth": depth}
        return {"book": world.book, "task": task}
    raise AssertionError(f"no world of depth {depth} after {MOST_TRIES} tries")


@lru_cache(maxsize=MOST_KEPT)
def batch(seed: int, count: int) -> tuple[dict, ...]:
    rng = random.Random(seed)
    return tuple(_make(rng, f"invented-{seed}-{at}", DEPTHS[at % len(DEPTHS)]) for at in range(count))
