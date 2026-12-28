"""What was said before an answer, and by whom. A row says who spoke last only when it wasn't a person."""

from __future__ import annotations

PERSON, TOOL = "user", "tool"


def taught(row: dict) -> list[str]:
    """Every answer that an example teaches: those marked in its earlier messages, then the last one."""
    earlier = [row["history"][place]["content"] for place in row.get("learned", ())]
    return [*earlier, row["answer"]]


def marked(row: dict) -> dict:
    """The marks of an example that teaches more than its last answer, ready to be copied into another row."""
    return {"learned": list(row["learned"])} if row.get("learned") else {}


def before(row: dict) -> dict:
    """The earlier messages of an example or of a test question, ready to be copied into another row."""
    speaker = row.get("speaker", PERSON)
    assert speaker in (PERSON, TOOL), f"{speaker!r} can't be answered"
    return {"history": row.get("history", [])} | ({"speaker": speaker} if speaker != PERSON else {})


def halfway(row: dict) -> dict:
    """The message that the middle one of an example's answers follows, with what came before it. The last
    answer of a conversation is often the easiest, so it says little about what the model has learned."""
    if not row.get("learned"):
        return row
    place = row["learned"][len(row["learned"]) // 2]
    asked = row["history"][place - 1]
    return {
        "question": asked["content"],
        "history": row["history"][: place - 1],
        "speaker": TOOL if asked["role"] == TOOL else PERSON,
    }
