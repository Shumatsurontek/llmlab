"""Questions with one right set of answers, drawn by code. The same seed gives the same questions.

A question is kept only if taking any relation for one of its rivals gives other answers, so a guess
doesn't pay."""

from __future__ import annotations

import itertools
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from ontology.worlds import IN, OUT, SYLLABLES, Graph, Step, World

IN_THE_GRAPH = ("1 hop", "2 hops", "3 hops", "4 hops", "group of kinds", "two conditions")
NOT_IN_THE_GRAPH = ("missing relation", "cut edge", "missing name")
MOST_NEIGHBOURS, MOST_REACHED, MOST_ANSWERS = 12, 4, 4
MOST_GRAPHS, TRIES_PER_GRAPH, MOST_NAME_TRIES = 20000, 200, 1000


@dataclass
class Question:
    text: str
    sides: list[tuple[str, list[Step]]]
    group: str | None = None
    kind: str = ""
    right: list[str] = field(default_factory=list)
    lacks: str | None = None

    @property
    def named(self) -> list[str]:
        return [start for start, _ in self.sides]


def answers(graph: Graph, question: Question) -> set[str]:
    reached = set.intersection(*(graph.walk(start, steps) for start, steps in question.sides))
    return graph.in_group(reached, question.group)


def _wording(world: World, start: str, steps: list[Step]) -> str:
    text = start
    for name, way in steps:
        relation = world.relations[name]
        words = relation.outward if way == OUT else relation.inward
        text = words.format(K=world.plural[world.reached((name, way))], x=text)
    return text


def _chain(graph: Graph, rng: random.Random, hops: int) -> tuple[str, list[Step], set[str]] | None:
    """A walk that never meets the same thing twice."""
    start = rng.choice(list(graph.sort))
    front, seen, steps, kind = {start}, {start}, [], graph.kind[start]
    for _ in range(hops):
        step = rng.choice([x for x in graph.ways(kind) if not steps or x[0] != steps[-1][0]])
        if any(len(graph.near[thing, *step]) > MOST_NEIGHBOURS for thing in front):
            return None
        new = {other for _, other in graph.follow(front, step)}
        if not new or new & seen or len(new) > MOST_REACHED:
            return None
        steps.append(step)
        front, seen, kind = new, seen | new, graph.world.reached(step)
    return start, steps, front


def _two_conditions(graph: Graph, rng: random.Random) -> Question | None:
    first = _chain(graph, rng, rng.choice((1, 1, 2)))
    if not first or len(first[2]) < 2:
        return None
    start, steps, reached = first
    target = rng.choice(sorted(reached))
    ways = [x for x in graph.ways(graph.kind[target]) if x[0] != steps[-1][0] and graph.near[target, *x]]
    if not ways:
        return None
    step = rng.choice(ways)
    other = rng.choice(sorted(x for _, x in graph.near[target, *step]))
    back = (step[0], IN if step[1] == OUT else OUT)
    second = {x for _, x in graph.near[other, *back]}
    both = reached & second
    if other == start or not second - both or not reached - both or len(second) > MOST_REACHED:
        return None
    world, sides = graph.world, [(start, steps), (other, [back])]
    parts = "; ".join(_wording(world, *side) for side in sides)
    return Question(f"Which {world.plural[graph.kind[target]]} are in both of these groups: {parts}?", sides)


def _one_thing(graph: Graph, rng: random.Random, shape: str) -> Question | None:
    grouped = shape == "group of kinds"
    found = _chain(graph, rng, rng.choice((1, 2)) if grouped else int(shape[0]))
    if not found:
        return None
    start, steps, reached = found
    world, text = graph.world, _wording(graph.world, start, steps)
    if not grouped:
        return Question(f"Which are {text}?", [(start, steps)])
    group = next(name for name, (kind, _) in world.groups.items() if kind == world.reached(steps[-1]))
    question = Question(f"Among {text}, which ones are {world.plural[group]}?", [(start, steps)], group)
    inside = answers(graph, question)
    return question if inside and inside != reached else None


def _tempting(graph: Graph, question: Question) -> list[set[str]]:
    """The answers when one relation or more is taken for its rival."""
    asked = [step for _, steps in question.sides for step in steps]
    others = []
    for swapped in itertools.product(*(graph.world.rivals(step) for step in asked)):
        if list(swapped) != asked:
            left = iter(swapped)
            sides = [(start, [next(left) for _ in steps]) for start, steps in question.sides]
            others.append(answers(graph, Question(question.text, sides, question.group)))
    return others


def _without_name(graph: Graph, rng: random.Random, question: Question) -> bool:
    old, steps = question.sides[0]
    for _ in range(MOST_NAME_TRIES):
        new = old[:-3] + rng.choice(SYLLABLES) + rng.choice(SYLLABLES)[:1]
        if new not in graph.sort:
            break
    else:
        raise AssertionError(f"no free name after {MOST_NAME_TRIES} tries")
    question.text = question.text.replace(old, new)
    question.sides[0] = (new, steps)
    return bool(re.fullmatch(r"[A-Z][a-z]+", new))


def _without_link(graph: Graph, rng: random.Random, question: Question, right: set[str]) -> bool | None:
    """Cuts what the question needs. None when the relation comes twice and nothing was cut."""
    side = rng.randrange(len(question.sides))
    start, steps = question.sides[side]
    hop = rng.randrange(len(steps))
    front = graph.walk(start, steps[:hop])
    if question.kind == "missing relation":
        name = steps[hop][0]
        if sum(step[0] == name for _, some in question.sides for step in some) > 1:
            return None
        graph.drop(name)
        question.lacks = name
    else:
        last = hop == len(steps) - 1 and (question.group is not None or len(question.sides) == 2)
        for edge, other in graph.follow(front, steps[hop]):
            if not last or other in right:
                graph.cut(edge)
    return not answers(graph, question) and any(_tempting(graph, question))


def one(world: World, rng: random.Random, kind: str) -> tuple[Graph, Question]:
    """A question of this kind, with a graph of its own."""
    for _ in range(MOST_GRAPHS):
        graph = Graph(world, rng)
        for _ in range(TRIES_PER_GRAPH):
            shape = kind if kind in IN_THE_GRAPH else rng.choice(IN_THE_GRAPH)
            two = shape == "two conditions"
            question = _two_conditions(graph, rng) if two else _one_thing(graph, rng, shape)
            if not question:
                continue
            right = answers(graph, question)
            if not 0 < len(right) <= MOST_ANSWERS or right in _tempting(graph, question):
                continue
            question.kind = kind
            if kind in IN_THE_GRAPH:
                question.right = sorted(right)
                return graph, question
            if kind == "missing name":
                if _without_name(graph, rng, question):
                    return graph, question
                continue
            good = _without_link(graph, rng, question, right)
            if good is None:
                continue
            if good:
                return graph, question
            break
    raise AssertionError(f"no question of the kind {kind!r} in {world.name}")


def draw(
    worlds: dict[str, World], counts: dict[str, int], seed: int
) -> Iterator[tuple[str, Graph, Question]]:
    """`counts` questions of each kind, shared out evenly between the worlds."""
    names = sorted(worlds)
    random.Random(seed).shuffle(names)
    plan = [kind for kind, count in counts.items() for _ in range(count)]
    drawn = ((names[k % len(names)], random.Random(seed * 1000 + k), kind) for k, kind in enumerate(plan))
    for name, rng, kind in drawn:
        yield name, *one(worlds[name], rng, kind)
