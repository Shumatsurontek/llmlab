"""Runs a path on a graph, and gives the links that prove the answers.

The model writes one path for each thing that the question names, one relation per line:

    kept_in <- book
    chosen_by -> teacher
    end: all

The last line is `end: all`, or `end: only` and a group. When no relation means what is asked, the model
writes `end: missing` alone."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ontology.worlds import IN, OUT, Graph, Step, World

MOST_STEPS = 4
MISSING = "end: missing"


class BadPath(ValueError):
    """What the model wrote isn't a path of this world."""


@dataclass(frozen=True)
class Path:
    steps: tuple[Step, ...]
    group: str | None = None


@dataclass
class Found:
    answers: list[str] = field(default_factory=list)
    proof: list[tuple[str, str, str]] = field(default_factory=list)
    why_not: str = ""


def read(world: World, start_kind: str, text: str) -> Path | None:
    """The path, or None when the model says that a relation is missing."""
    *lines, end = text.strip().splitlines() or [""]
    if end == MISSING and not lines:
        return None
    if not 1 <= len(lines) <= MOST_STEPS:
        raise BadPath(f"{len(lines)} steps, between 1 and {MOST_STEPS} are allowed")
    steps, kind = [], start_kind
    for line in lines:
        found = re.fullmatch(r"([a-z_]+) (->|<-) (.+)", line)
        if not found or found[1] not in world.relations:
            raise BadPath(f"not a relation of this world: {line!r}")
        step = (found[1], OUT if found[2] == "->" else IN)
        if world.left(step) != kind or world.reached(step).lower() != found[3]:
            raise BadPath(f"{line!r} doesn't go on from a {kind.lower()}")
        steps.append(step)
        kind = world.reached(step)
    if end == "end: all":
        return Path(tuple(steps))
    for group, (of, _) in world.groups.items():
        if of == kind and end == f"end: only {world.plural[group].lower()}":
            return Path(tuple(steps), group)
    raise BadPath(f"not an end for a {kind.lower()}: {end!r}")


def write(world: World, path: Path | None) -> str:
    if path is None:
        return MISSING
    lines = [f"{s[0]} {'->' if s[1] == OUT else '<-'} {world.reached(s).lower()}" for s in path.steps]
    end = f"only {world.plural[path.group].lower()}" if path.group else "all"
    return "\n".join([*lines, f"end: {end}"])


def run(graph: Graph, paths: dict[str, Path | None]) -> Found:
    """Follows one path from each named thing and keeps what they all reach."""
    for start, path in paths.items():
        if start not in graph.sort:
            return Found(why_not=f"nothing is called {start}")
        if path is None:
            return Found(why_not=f"no relation means what is asked about {start}")
        if absent := next((name for name, _ in path.steps if name not in graph.relations), None):
            return Found(why_not=f"this graph has no relation {absent}")
    reached = [graph.in_group(graph.walk(start, list(p.steps)), p.group) for start, p in paths.items() if p]
    both = set.intersection(*reached)
    if not both:
        return Found(why_not="the path leads to nothing")
    edges = dict.fromkeys(e for start, p in paths.items() if p for e in _proving(graph, start, p, both))
    return Found(sorted(both), [graph.edges[edge] for edge in edges])


def _proving(graph: Graph, start: str, path: Path, wanted: set[str]) -> list[str]:
    """The links on the way from the start to the answers, and no other."""
    fronts = [{start}]
    for step in path.steps:
        fronts.append({other for _, other in graph.follow(fronts[-1], step)})
    proof: list[str] = []
    for front, step in zip(reversed(fronts[:-1]), reversed(path.steps), strict=True):
        links = [(e, thing) for thing in sorted(front) for e, x in graph.near[thing, *step] if x in wanted]
        proof = [e for e, _ in links] + proof
        wanted = {thing for _, thing in links}
    return proof
