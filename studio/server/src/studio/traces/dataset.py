"""Brings a sample of a public dataset in, as an import like any other. Its data is read, never its code."""

from __future__ import annotations

import sqlite3
import time

from studio import hub
from studio.config import Paths
from studio.errors import Refused, StudioError
from studio.forms.number import last_line
from studio.limits import HUB_ROWS, HUB_TEST_ROWS, LEAST_TEST
from studio.traces import columns, drops, share, usecase
from studio.traces.columns import Column
from studio.traces.conversation import Conversation
from studio.traces.messages import Unreadable

SHOWN_ROWS = 60
SHOWN_CHARS = 1200
FORMAT = "Hugging Face dataset"
FREE_TEXT = "A judge on this Mac reads each answer with your rules. You check it on 20 answers."
BY_CODE = "Instant, free, and no judge."
ROLE_NAMES = {
    columns.QUESTION: "Message",
    columns.ANSWER: "Answer",
    columns.CHOICES: "Choices",
    columns.SYSTEM: "Instructions",
    columns.MESSAGES: "Conversation",
}


def _as_conversation(
    place: str, row: dict, known: dict[str, Column], chosen: dict, part: str
) -> Conversation:
    try:
        return Conversation(id=place, messages=columns.messages(row, known, chosen), part=part)
    except Unreadable as error:
        return Conversation(id=place, messages=(), problem=str(error), part=part)


def _answers(rows: list[Conversation]) -> list[tuple[Conversation, int]]:
    """Each answer that could be learned, with its place in its conversation."""
    return [
        (row, place)
        for row in rows
        if not row.problem
        for place in share.answers_in([vars(message) for message in row.messages])
    ]


def _learned(shape: usecase.Shape, choices: bool) -> tuple[str, str]:
    """What a model would learn from these answers, and how it would be scored."""
    if shape.kind == usecase.LABELS and choices:
        return "It would learn to choose the right answer", f"Code compares each letter. {BY_CODE}"
    if shape.kind == usecase.LABELS:
        count = len(shape.labels)
        return (
            f"It would learn to sort messages into {count} labels",
            f"Code compares each label with the right one. {BY_CODE}",
        )
    if shape.kind == usecase.MANY_LABELS:
        return "These answers are too many to be labels", ""
    if shape.kind == usecase.NUMBERS:
        return (
            "It would learn to find the right number",
            f"Code compares each number with the right one. {BY_CODE}",
        )
    if shape.kind == usecase.CALLS:
        return "It would learn to call a tool", f"Code compares the tool and its values. {BY_CODE}"
    return "It would learn to write an answer", FREE_TEXT


class _Source:
    """One part of a dataset, with the columns that the person chose."""

    def __init__(self, about: dict, config: str, split: str, chosen: dict | None) -> None:
        splits = next((part["splits"] for part in about["parts"] if part["name"] == config), None)
        if splits is None or split not in {entry["name"] for entry in splits}:
            raise StudioError(f"{about['id']} has no part named {config}, {split}")
        self.about, self.config, self.split, self.splits = about, config, split, splits
        self.columns = hub.columns_of(about["id"], config, split)
        self.chosen = chosen or columns.guess(self.columns)
        self.refusal = columns.refusal(self.columns, self.chosen)
        self.bytes = 0

    def read(self, split: str, count: int, part: str) -> list[Conversation]:
        known, wanted = columns.checked(self.columns, self.chosen), tuple(columns.used(self.chosen))
        drawn = hub.sample(self.about["id"], self.config, split, wanted, count, self.about["revision"])
        self.bytes += drawn.bytes
        return [
            _as_conversation(f"{split}-{place}", row, known, self.chosen, part) for place, row in drawn.rows
        ]

    def test(self) -> tuple[str, list[Conversation]]:
        """The first part kept for tests whose answers are not hidden."""
        for name in hub.test_splits(self.splits, self.split):
            rows = self.read(name, HUB_TEST_ROWS, share.TEST)
            if len(_answers(rows)) >= LEAST_TEST:
                return name, rows
        return "", []


def _shown(row: Conversation, place: int, numbers: bool) -> dict:
    """`end` is the line that holds the number, which a long answer would hide."""
    said = " ".join(message.text for message in row.messages[:place] if message.role != "system")
    answer = row.messages[place].text.strip()
    end = last_line(answer) if numbers else answer
    return {
        "message": said[:SHOWN_CHARS],
        "answer": answer[:SHOWN_CHARS],
        "end": "" if end == answer else end[:SHOWN_CHARS],
    }


def look(dataset: str, config: str, split: str, chosen: dict | None, rows: int) -> dict:
    """What a model would learn from these columns, read on the very rows that an import would take."""
    source = _Source(hub.about(dataset), config, split, chosen)
    told = {
        "columns": [{"name": column.name, "kind": column.kind} for column in source.columns],
        "chosen": source.chosen,
    }
    if source.refusal:
        empty = {"score": "", "rows": [], "takes": 0, "test_from": "", "bytes": 0, "problems": 0}
        return {**told, **empty, "title": "What should it learn?", "stop": source.refusal}
    found = source.read(split, rows, "")
    answers = _answers(found)
    test_from, _ = source.test()
    problems, numbers = [row.problem for row in found if row.problem], False
    if not answers:
        stop = f"No row can be used. {problems[0]}." if problems else "No row holds an answer."
        title, score = "These columns hold nothing to learn", ""
    else:
        shape = usecase.shape_of([row.messages[place].text for row, place in answers])
        numbers = shape.kind == usecase.NUMBERS
        title, score = _learned(shape, bool(source.chosen[columns.CHOICES]))
        stop = shape.problem
    return {
        **told,
        "title": title,
        "score": score,
        "stop": stop,
        "rows": [_shown(row, place, numbers) for row, place in answers[:SHOWN_ROWS]],
        "takes": len(found),
        "problems": len(problems),
        "test_from": test_from,
        "bytes": source.bytes,
    }


def bring(
    connection: sqlite3.Connection,
    paths: Paths,
    *,
    dataset: str,
    config: str,
    split: str,
    chosen: dict,
    rows: int,
) -> dict:
    """Draws rows to learn from, and a test from the part that the authors kept for one."""
    if not 1 <= rows <= HUB_ROWS:
        raise Refused(f"One import takes at most {HUB_ROWS:,} rows to learn from")
    about = hub.about(dataset)
    if about["problem"]:
        raise Refused(about["problem"])
    began = time.monotonic()
    source = _Source(about, config, split, chosen)
    if source.refusal:
        raise Refused(source.refusal)
    found = source.read(split, rows, "")
    test_from, tests = source.test()
    fields = {ROLE_NAMES[role]: chosen[role] for role in ROLE_NAMES if chosen[role]}
    if chosen[columns.MORE]:
        fields["Added to the message"] = ", ".join(chosen[columns.MORE])
    return drops.add_dataset(
        connection,
        paths,
        [*found, *tests],
        file={"name": about["id"], "bytes": source.bytes, "format": FORMAT, "fields": fields, "not_used": {}},
        origin={
            "kind": "hub",
            **{name: about[name] for name in ("id", "revision", "licence", "link")},
            "config": config,
            "split": split,
            "test_split": test_from,
        },
        read_seconds=time.monotonic() - began,
    )
