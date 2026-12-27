"""What was said before an answer, and by whom. A row says who spoke last only when it wasn't a person."""

from __future__ import annotations

PERSON, TOOL = "user", "tool"


def before(row: dict) -> dict:
    """The earlier messages of an example or of a test question, ready to be copied into another row."""
    speaker = row.get("speaker", PERSON)
    assert speaker in (PERSON, TOOL), f"{speaker!r} can't be answered"
    return {"history": row.get("history", [])} | ({"speaker": speaker} if speaker != PERSON else {})
