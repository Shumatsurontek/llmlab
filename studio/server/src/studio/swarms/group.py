"""Who is in a conversation, and how that changes. An agent keeps its seat for good, so that each message
always finds its author: one that leaves is only marked, and one that comes back takes its own seat again. Its
place in the meadow is another thing, and is free again once it has left."""

from __future__ import annotations

import json

from studio import memory
from studio.errors import Refused
from studio.swarms import colors
from studio.swarms.limits import TALK_AGENTS, TALK_FEWEST

FEWEST, MOST = "Two is the least. Bring someone in first.", "Four is the most. Take one out first."
KEPT_FREE_GB = 4.0


def started(agents: list[dict]) -> list[dict]:
    """The first ones, in the order they were chosen. Each keeps its color unless an earlier one is close."""
    those: list[dict] = []
    for place, agent in enumerate(agents):
        looks = {"color": colors.for_newcomer(agent, those), "place": agent.get("place", place)}
        those.append({**agent, **looks, "here": True})
    return those


def read(stored: str) -> list[dict]:
    """The agents by seat. Those of a conversation from before anybody could join were all there."""
    agents = json.loads(stored)
    return agents if all("here" in agent for agent in agents) else started(agents)


def here(agents: list[dict]) -> list[dict]:
    return [agent for agent in agents if agent["here"]]


def seat_of(agents: list[dict], agent_id: str) -> int | None:
    return next((seat for seat, one in enumerate(agents) if one["id"] == agent_id), None)


def after(agents: list[dict], joins: dict | None, leaves: str | None) -> tuple[list[dict], list[dict]]:
    """The group once one has left, one has joined, or both at once, and who that was, by seat. Nobody else
    changes."""
    agents, moved, freed = list(agents), [], None
    if leaves is not None:
        seat = seat_of(agents, leaves)
        if seat is None or not agents[seat]["here"]:
            raise Refused("This agent isn't in the conversation.")
        freed = agents[seat]["place"]
        agents[seat] = {**agents[seat], "here": False}
        moved.append({"seat": seat, "joined": False})
    if joins is not None:
        seat = seat_of(agents, joins["id"])
        newcomer = _welcome(agents, seat, joins, freed)
        agents = [*agents, newcomer] if seat is None else [*agents[:seat], newcomer, *agents[seat + 1 :]]
        moved.append({"seat": len(agents) - 1 if seat is None else seat, "joined": True})
    if len(here(agents)) < TALK_FEWEST:
        raise Refused(FEWEST)
    return agents, moved


def _welcome(agents: list[dict], seat: int | None, joins: dict, freed: int | None) -> dict:
    present = here(agents)
    if seat is not None and agents[seat]["here"]:
        raise Refused(f"{agents[seat]['name']} is already in the conversation.")
    if len(present) >= TALK_AGENTS:
        raise Refused(MOST)
    known = (
        joins if seat is None else {**agents[seat], "file": joins["file"], "memory_gb": joins["memory_gb"]}
    )
    others = [one for one in agents if one["id"] != joins["id"]]
    if any(one["name"].lower() == known["name"].lower() for one in others):
        raise Refused(f"Somebody called {known['name']} was already in this conversation. Change one name.")
    color = colors.for_newcomer(known, present, [one for one in others if not one["here"]])
    empty = [place for place in range(TALK_AGENTS) if place not in {one["place"] for one in present}]
    place = next(one for one in (freed, joins.get("place"), *empty) if one in empty)
    return {**known, "color": color, "place": place, "here": True}


def files(agents: list[dict]) -> dict[str, float]:
    """The models that a group needs, with their memory. Two agents of the same file share one."""
    return {agent["file"]: agent["memory_gb"] for agent in here(agents)}


def free_gb() -> float:
    """What this Mac can give without slowing the other apps down."""
    return max(0.0, memory.available_gb(memory.read()) - KEPT_FREE_GB)


def refuse_if_too_big(agent: dict, free: float) -> None:
    if agent["memory_gb"] > free:
        raise Refused(
            f"{agent['name']} needs {agent['memory_gb']:.1f} GB of memory "
            f"and this Mac has {free:.1f} GB free. The others go on."
        )
