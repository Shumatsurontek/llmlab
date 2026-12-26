"""What can be counted at each place of the line inside a model, for one form of answer.

A form names a few scores that code alone can give. Two of them never mix: whether the right answer is there
however it is written, and whether it is written as agreed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Look:
    """`knows` marks the scores about the right answer, the others are about its form."""

    name: str
    title: str
    short: str
    knows: bool


@dataclass(frozen=True, kw_only=True)
class Group:
    """Scores of the same questions. `questions` names them after a count, and is empty for all messages.
    `silent` says what the original can't tell when it never answers as agreed."""

    id: str
    name: str
    looks: tuple[Look, ...]
    questions: str = ""
    silent: str = ""


@dataclass(frozen=True, kw_only=True)
class Mark:
    """Under a real answer. `right` is None when it is right in another form, or has no agreed form."""

    right: bool | None
    note: str = ""


@dataclass(frozen=True, kw_only=True)
class Looks:
    """`known` and `agreed` are the two scores that the headline compares, `agreed` holds one or more.
    `things` is what the known score counts, `no_sign` says that it did not rise, and `written` is how they
    are agreed to be written."""

    rule: int
    groups: tuple[Group, ...]
    known: str
    agreed: tuple[str, ...]
    things: str
    no_sign: str
    written: str
    generous: str
    grade: Callable[[str, str, bool], dict[str, bool]]
    mark: Callable[[str, str, bool], Mark | None]
