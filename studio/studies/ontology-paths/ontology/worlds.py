"""Made-up worlds: kinds of things, and three rival relations between each pair of kinds that is linked."""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

THINGS_PER_KIND = 150
MOST_NAME_TRIES = 1000
RELATIONS, RIVALS = 12, 3
OUT_DEGREES, OUT_WEIGHTS = (0, 1, 2, 3), (2, 5, 2, 1)
SYLLABLES = [
    "ba", "ke", "lo", "mi", "nu", "ra", "so", "ti", "ve", "zu", "dra", "fen",
    "gol", "hin", "jor", "kal", "mor", "nes", "pil", "quo", "ras", "tul", "vor", "wen",
]  # fmt: skip
OUT, IN = "out", "in"

Step = tuple[str, str]


@dataclass(frozen=True)
class Relation:
    """`outward` asks for what a thing points to, `inward` for what points to it."""

    source: str
    target: str
    outward: str
    inward: str


@dataclass
class World:
    name: str
    plural: dict[str, str] = field(default_factory=dict)
    sorts: dict[str, list[str]] = field(default_factory=dict)
    groups: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    relations: dict[str, Relation] = field(default_factory=dict)

    def reached(self, step: Step) -> str:
        relation = self.relations[step[0]]
        return relation.target if step[1] == OUT else relation.source

    def left(self, step: Step) -> str:
        relation = self.relations[step[0]]
        return relation.source if step[1] == OUT else relation.target

    def rivals(self, step: Step) -> list[Step]:
        """The relations between the same two kinds, this one included."""
        ends = self.relations[step[0]]
        same = (ends.source, ends.target)
        return [(name, step[1]) for name, r in self.relations.items() if (r.source, r.target) == same]


def _noun(text: str) -> tuple[str, str]:
    one, _, many = text.strip().partition("/")
    return one, many or one[0].lower() + one[1:] + "s"


def read(path: Path) -> dict[str, World]:
    """A file of worlds: `== name`, one line per kind, one line per relation.

    `Kind: Group(Sort, Sort), Sort`, then `relation | From | To | outward wording | inward wording`."""
    worlds: dict[str, World] = {}
    world = World("")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("=="):
            world = World(line.split()[1])
            assert world.name not in worlds, f"{world.name} is there twice"
            worlds[world.name] = world
        elif "|" in line:
            name, source, target, outward, inward = (part.strip() for part in line.split("|"))
            assert source in world.sorts and target in world.sorts, line
            assert all("{K}" in x and x.endswith("{x}") for x in (outward, inward)), line
            world.relations[name] = Relation(source, target, outward, inward)
        else:
            head, rest = line.split(": ")
            kind, world.plural[kind] = _noun(head)
            found = re.fullmatch(r"(.+?)\((.+?), (.+?)\), (.+)", rest)
            assert found, line
            names = []
            for text in found.groups():
                one, world.plural[one] = _noun(text)
                names.append(one)
            group, *world.sorts[kind] = names
            world.groups[group] = (kind, names[1:3])
    for world in worlds.values():
        pairs = Counter((r.source, r.target) for r in world.relations.values())
        assert len(world.relations) == RELATIONS and set(pairs.values()) == {RIVALS}, world.name
    return worlds


class Graph:
    """One world filled with made-up names. The same `rng` state gives the same graph."""

    def __init__(self, world: World, rng: random.Random) -> None:
        self.world = world
        self.relations = dict(world.relations)
        self.sort: dict[str, str] = {}
        self.kind: dict[str, str] = {}
        self.edges: dict[str, tuple[str, str, str]] = {}
        self.near: dict[tuple[str, str, str], list[tuple[str, str]]] = defaultdict(list)
        members: dict[str, list[str]] = defaultdict(list)
        for kind, sorts in world.sorts.items():
            for _ in range(THINGS_PER_KIND):
                name = self._new_name(rng)
                self.sort[name], self.kind[name] = rng.choice(sorts), kind
                members[kind].append(name)
        for name, relation in self.relations.items():
            for thing in members[relation.source]:
                count = rng.choices(OUT_DEGREES, OUT_WEIGHTS)[0]
                for other in rng.sample(members[relation.target], count):
                    self.add(thing, name, other)

    def _new_name(self, rng: random.Random) -> str:
        for _ in range(MOST_NAME_TRIES):
            name = "".join(rng.choice(SYLLABLES) for _ in range(3)).capitalize()
            if name not in self.sort:
                return name
        raise AssertionError(f"no free name after {MOST_NAME_TRIES} tries")

    def add(self, thing: str, relation: str, other: str) -> None:
        edge = f"e{len(self.edges) + 1}"
        self.edges[edge] = (thing, relation, other)
        self.near[thing, relation, OUT].append((edge, other))
        self.near[other, relation, IN].append((edge, thing))

    def cut(self, edge: str) -> None:
        thing, relation, other = self.edges.pop(edge)
        self.near[thing, relation, OUT].remove((edge, other))
        self.near[other, relation, IN].remove((edge, thing))

    def drop(self, relation: str) -> None:
        """Takes a relation out of this graph, with all its links."""
        for edge in [e for e, (_, name, _) in self.edges.items() if name == relation]:
            self.cut(edge)
        del self.relations[relation]

    def ways(self, kind: str) -> list[Step]:
        """Every relation that can be followed from a thing of this kind."""
        outward = [(name, OUT) for name, r in self.relations.items() if r.source == kind]
        return outward + [(name, IN) for name, r in self.relations.items() if r.target == kind]

    def follow(self, things: set[str], step: Step) -> list[tuple[str, str]]:
        return [link for thing in things for link in self.near[thing, *step]]

    def walk(self, start: str, steps: list[Step]) -> set[str]:
        things = {start}
        for step in steps:
            things = {other for _, other in self.follow(things, step)}
        return things

    def in_group(self, things: set[str], group: str | None) -> set[str]:
        return things if group is None else {x for x in things if self.sort[x] in self.world.groups[group][1]}
