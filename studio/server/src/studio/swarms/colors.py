"""The colors of the agents, and what keeps two of the same animal from looking the same. Two different
animals can share a color: their shape and their name tell them apart."""

from __future__ import annotations

from collections.abc import Sequence

from studio.swarms.limits import TALK_AGENTS

COLORS = ("blue", "straw", "brick", "cyan", "plum", "ochre", "cream", "lilac")
CLOSE_COLORS = (
    *(("brick", "ochre"), ("plum", "cream"), ("cyan", "cream"), ("brick", "lilac")),
    *(("blue", "plum"), ("straw", "cyan"), ("cyan", "lilac"), ("straw", "ochre")),
)


def _close(one: str, other: str) -> bool:
    """Close for somebody who confuses red and green, or at the size used beside a message."""
    return one == other or (one, other) in CLOSE_COLORS or (other, one) in CLOSE_COLORS


def _has_room(worn: Sequence[str]) -> bool:
    """Whether a group can still grow to its limit with animals of this kind that never look the same."""
    return len(worn) >= TALK_AGENTS or any(
        not any(_close(color, other) for other in worn) and _has_room([*worn, color]) for color in COLORS
    )


def for_newcomer(agent: dict, here: list[dict], gone: Sequence[dict] = ()) -> str:
    """Those who are here keep their colors, so only the newcomer can change. It keeps its own unless one of
    its animal wears a close one or wore it before leaving. Another is chosen to leave some for the next."""
    animal = agent["animal"]
    worn = [one["color"] for one in here if one["animal"] == animal]
    before = [one["color"] for one in gone if one["animal"] == animal]

    def cost(color: str) -> tuple[bool, int, int, bool, bool]:
        close, was_close = (sum(_close(color, other) for other in those) for those in (worn, before))
        return color in worn, close, was_close, color != agent["color"], not _has_room([*worn, color])

    return min((agent["color"], *COLORS), key=cost)
