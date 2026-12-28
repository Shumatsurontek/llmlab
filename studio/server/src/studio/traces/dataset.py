"""Brings a sample of a public dataset in, as an import like any other. Its data is read, never its code."""

from __future__ import annotations

import random
import sqlite3
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from studio import hub
from studio.bring import counts, selection, summary, teach
from studio.bring.selection import Facet, Row, Selection
from studio.checks import normalise
from studio.config import Paths
from studio.errors import Refused, StudioError
from studio.limits import HUB_ROWS, HUB_TEST_ROWS, LEAST_TEST
from studio.traces import columns, drops, share, usecase
from studio.traces.conversation import Conversation

FORMAT = "Hugging Face dataset"
ROLE_NAMES = {
    columns.QUESTION: "Message",
    columns.ANSWER: "Answer",
    columns.CHOICES: "Choices",
    columns.SYSTEM: "Instructions",
    columns.MESSAGES: "Conversation",
}


def _with(labels: list[str], rows: list[Row], thoughts: bool) -> list[Row]:
    """The rows with one of these labels. Those that can't be read are not of any."""
    kept = {normalise(label) for label in labels}
    said = ((row, row.said(thoughts)) for row in rows)
    return [row for row, held in said if held and normalise(held.messages[-1].text) in kept]


class _Source:
    """One part of a dataset, with the columns and the rows that the person chose."""

    def __init__(
        self, about: dict, config: str, split: str, chosen: dict | None, kept_in: Path | None = None
    ) -> None:
        splits = next((part["splits"] for part in about["parts"] if part["name"] == config), None)
        if splits is None or split not in {entry["name"] for entry in splits}:
            raise StudioError(f"{about['id']} has no part named {config}, {split}")
        self.about, self.config, self.split, self.splits = about, config, split, splits
        self.columns, self._first = hub.columns_and_row(about["id"], config, split)
        self.chosen = chosen or columns.guess(self.columns)
        self.refusal = columns.refusal(self.columns, self.chosen)
        self.bytes, self._kept_in = 0, kept_in
        self._sorting: list[Facet] | None = None
        self.selection = selection.EVERY_ROW
        self.main = ""
        self.told: dict[str, int | bool] = {}

    def _read(self, split: str, count: int) -> list[Row]:
        known = columns.checked(self.columns, self.chosen)
        counted = counts.of_the_whole(self.about["id"], self.config, self.split)
        sorting = selection.to_read(self.columns, self.chosen, self._first, counted)
        wanted = tuple(dict.fromkeys([*columns.used(self.chosen), *sorting]))
        drawn = hub.sample(
            self.about["id"], self.config, split, wanted, count, self.about["revision"], self._kept_in
        )
        self.bytes += drawn.bytes
        rows, self._sorting = selection.prepared(list(known.values()), self.chosen, drawn.rows, self._sorting)
        return rows

    def learned(self, asked: Selection, count: int, labels: list[str] | None) -> list[Row]:
        """As many examples as asked, drawn among the rows that are kept. All of those that match come when
        they are few, so that the import also says which ones can't be read."""
        rows = self._read(self.split, hub.MOST_DRAWN)
        read = len(rows)
        self.selection = selection.settled(asked, self._sorting, rows)
        self.main = selection.main_of(rows, self._sorting)
        unclear = selection.asked_of(self._sorting, self.selection.keep)
        if unclear and not labels and not self._sorts(rows):
            raise Refused(f"Say first which rows to keep by {unclear}")
        rows = [row for row in rows if selection.matches(row, self.selection)]
        rows = _with(labels, rows, self.selection.thoughts) if labels else rows
        fit = [row for row in rows if selection.problem_of(row, self.selection) != teach.TOO_LONG]
        size = next(entry["rows"] for entry in self.splits if entry["name"] == self.split)
        self.told = {
            "too_long": len(rows) - len(fit),
            "tokens": self.selection.tokens,
            "read": read,
            "every": size <= read,
        }
        good = selection.kept(fit, self.selection)
        if len(good) <= count and len(fit) <= HUB_ROWS:
            return fit
        name = f"{self.about['id']} {self.config} {self.split}"
        return random.Random(name).sample(good, min(count, len(good)))

    def _sorts(self, rows: list[Row]) -> bool:
        said = [held for row in rows if (held := row.said(self.selection.thoughts))]
        answers = [held.messages[-1].text for held in said]
        return usecase.shape_of(answers).kind in teach.LABELLED

    def test(self, labels: list[str] | None = None) -> tuple[str, list[Row]]:
        """The first part kept for tests whose answers are not hidden, with the same choices. A column that
        this part leaves empty can't sort it."""
        for name in hub.test_splits(self.splits, self.split):
            rows = self._read(name, HUB_TEST_ROWS)
            told = {column for row in rows for column, value in row.values.items() if value}
            keep = {column: values for column, values in self.selection.keep.items() if column in told}
            chosen = replace(self.selection, keep=keep)
            rows = _with(labels, rows, chosen.thoughts) if labels else rows
            rows = [row for row in rows if selection.matches(row, chosen)]
            if sum(not selection.problem_of(row, chosen) for row in rows) >= LEAST_TEST:
                return name, rows
        return "", []

    def subjects(self, rows: list[Row]) -> dict[str, str]:
        """What each value of the main column is called. Nothing when a row has none, or when all agree."""
        held = {row.values.get(self.main, "") for row in rows}
        return {value: value.replace("_", " ") for value in held} if len(held) > 1 and "" not in held else {}

    def conversation(self, row: Row, split: str, part: str, subjects: dict[str, str]) -> Conversation:
        """The whole conversation, up to its last answer that is short enough."""
        place = f"{split}-{row.place}"
        if row.problem:
            return Conversation(id=place, messages=(), problem=row.problem, part=part)
        known = {column.name: column for column in self.columns}
        said = columns.messages(row.row, known, self.chosen)
        said = said if self.selection.thoughts else selection.plain(said)
        messages = selection.shortened(said, self.selection.tokens)
        about = subjects.get(row.values.get(self.main, ""), "")
        return Conversation(id=place, messages=messages, part=part, about=about)


def bring(
    connection: sqlite3.Connection,
    paths: Paths,
    *,
    dataset: str,
    config: str,
    split: str,
    chosen: dict,
    rows: int,
    labels: list[str] | None = None,
    chosen_rows: dict | None = None,
    before_keeping: Callable[[], None] = lambda: None,
) -> dict:
    """Draws rows to learn from, and a test from the part that the authors kept for one. `labels` keeps only
    the rows that have one of them, and `chosen_rows` those that the person chose, in both."""
    if not 1 <= rows <= HUB_ROWS:
        raise Refused(f"One import takes at most {HUB_ROWS:,} rows to learn from")
    about = hub.about(dataset)
    if about["problem"]:
        raise Refused(about["problem"])
    began = time.monotonic()
    source = _Source(about, config, split, chosen, paths.dataset_rows)
    if source.refusal:
        raise Refused(source.refusal)
    found = source.learned(summary.select(chosen_rows), rows, labels)
    test_from, tests = source.test(labels)
    subjects = source.subjects([*found, *tests])
    learned = [source.conversation(row, split, "", subjects) for row in found]
    asked = [source.conversation(row, test_from, share.TEST, subjects) for row in tests]
    fields = {ROLE_NAMES[role]: chosen[role] for role in ROLE_NAMES if chosen[role]}
    if chosen[columns.MORE]:
        fields["Added to the message"] = ", ".join(chosen[columns.MORE])
    return drops.add_dataset(
        connection,
        paths,
        [*learned, *asked],
        file={"name": about["id"], "bytes": source.bytes, "format": FORMAT, "fields": fields, "not_used": {}},
        origin={
            "kind": "hub",
            **{name: about[name] for name in ("id", "revision", "licence", "link")},
            "config": config,
            "split": split,
            "test_split": test_from,
            "kept": selection.in_words(source.selection),
            **source.told,
        },
        read_seconds=time.monotonic() - began,
        before_keeping=before_keeping,
    )
