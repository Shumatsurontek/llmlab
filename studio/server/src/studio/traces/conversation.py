"""One shape for every source: who said what, in order."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True, kw_only=True)
class Message:
    role: str
    text: str

    def __post_init__(self) -> None:
        assert self.role in ROLES, f"{self.role!r} is not a role"


@dataclass(frozen=True, kw_only=True)
class Conversation:
    """`problem` says why it can't be read whole. A conversation is never kept with a part missing.
    `part` is "test" when its authors kept it for a test. `about` is its value in the column that a dataset
    sorts its rows by, such as a subject."""

    id: str
    messages: tuple[Message, ...]
    at: str = ""
    rated: str = ""
    written_by: str = ""
    person: str = ""
    source: str = ""
    problem: str = ""
    part: str = ""
    about: str = ""

    def as_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(row: dict) -> Conversation:
        return Conversation(**{**row, "messages": tuple(Message(**message) for message in row["messages"])})


def call_text(name: str, arguments: object) -> str:
    """A tool call as the text that a model learns to write, whatever its source."""
    return json.dumps({"tool": name, "arguments": arguments}, ensure_ascii=False)
