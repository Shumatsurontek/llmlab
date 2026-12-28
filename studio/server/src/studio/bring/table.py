"""The columns of a file whose names don't say what each one is for. The file is read again at each choice,
and nothing of it is kept before the person takes it. What the page shows is masked, as after an import."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from studio.bring import own, summary, teach
from studio.bring.summary import Source
from studio.bring.watch import FEW
from studio.traces import columns, formats, names, privacy
from studio.traces.columns import ANSWER, OTHER, TEXT
from studio.traces.conversation import Conversation, Message
from studio.traces.usecase import MOST_LABELS

EMPTY = "Empty in every row"


def _masked(texts: list[str]) -> list[tuple[str, str]]:
    """Each text as it would be learned, and as a page shows it, with [NAME] in place of a name."""
    said = Conversation(id="columns", messages=tuple(Message(role="user", text=text) for text in texts))
    hidden, pieces, _ = privacy.mask(said, (), find_names=names.available(), only=None)
    shown = [own.marked({"pieces": parts}) for parts in pieces]
    return [(message.text, text) for message, text in zip(hidden.messages, shown, strict=True)]


def _masked_answers(source: Source) -> Source:
    """A label can be a name. Few answers are masked before they are counted, so that no page says one."""
    column = source.chosen[ANSWER]
    if {held.name: held.kind for held in source.columns}.get(column) != TEXT:
        return source
    said = sorted({str(row.get(column) or "").strip() for _, row in source.rows})
    if len(said) > MOST_LABELS:
        return source
    instead = dict(zip(said, (text for text, _ in _masked(said)), strict=True))
    rows = (
        (place, {**row, column: instead[str(row.get(column) or "").strip()]}) for place, row in source.rows
    )
    return replace(source, rows=tuple(rows))


def _answer(source: Source) -> dict:
    """What these columns teach, without the rows."""
    answer, *_ = summary.one(_masked_answers(source), source.chosen)
    if answer["hills_are"] == teach.A_LABEL and len(answer["keeps"]) == MOST_LABELS:
        hidden = _masked([hill["name"] for hill in answer["hills"]])
        answer["hills"] = [
            {**hill, "name": text} for hill, (text, _) in zip(answer["hills"], hidden, strict=True)
        ]
    if len(answer["hills"]) > MOST_LABELS:
        answer["hills"] = []
    return {**answer, "keeps": [], "examples": [], "amounts": []}


def of(path: Path, name: str, *, only_whole: bool, chosen: dict | None) -> dict:
    """The same summary as a dataset has, without any of its rows."""
    rows = formats.rows_of(path, name, only_whole=only_whole)
    held = columns.seen_in(rows)
    known = {column.name for column in held}
    blank = [column for column in rows[0] if isinstance(column, str) and column not in known]
    chosen = chosen or columns.guess(held)
    shown = [
        [text for _, text in _masked([summary.first_of(column, row) for column in held])]
        for row in rows[: summary.FIRST_ROWS]
    ]
    told = {
        "columns": [
            *(
                {"name": column.name, "kind": column.kind, "firsts": [row[place] for row in shown]}
                for place, column in enumerate(held)
            ),
            *({"name": column, "kind": OTHER, "firsts": [EMPTY]} for column in blank),
        ],
        "chosen": chosen,
        "rows": len(rows),
        "examples": len(rows),
        "few": len(rows) < FEW,
        "stop": columns.refusal(held, chosen),
        "languages": [],
        "watch": [],
    }
    if told["stop"]:
        return {**told, "answers": []}
    every = tuple((f"row-{number}", row) for number, row in enumerate(rows, 1))
    source = Source(
        config="",
        split="",
        columns=held,
        chosen=chosen,
        rows=every,
        size=len(rows),
        whole={},
        first=rows[0],
    )
    return {**told, "answers": [_answer(source)]}
