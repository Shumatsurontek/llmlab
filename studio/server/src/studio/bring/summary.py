"""One dataset of Hugging Face before anything is taken: what a model would learn from it, how much there is,
and what to watch. `teach` does the counting, the same for every source.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from studio import hub
from studio.bring import chosen as shelf
from studio.bring import counts, teach, watch
from studio.bring.counts import Counted
from studio.bring.teach import Held, Read
from studio.checks import normalise
from studio.config import Paths
from studio.errors import StudioError
from studio.limits import HUB_ROWS, HUB_WHOLE_BYTES, LEAST_TEST
from studio.traces import columns, drops, share, usecase
from studio.traces.columns import (
    ANSWER,
    CHOICES,
    LABEL,
    MESSAGES,
    MORE,
    NUMBER,
    QUESTION,
    SYSTEM,
    TEXT,
    Column,
)
from studio.traces.conversation import Conversation
from studio.traces.messages import Unreadable

VERSION = 8
MOST_KEPT = 120
MOST_ANSWERS = 4
FIRST_CHARS = 200
AMOUNTS = (500, 1_000, 2_000, 4_000)
ABOUT_THE_ROW = {
    "language",
    "lang",
    "locale",
    "model",
    "model_name",
    "origin",
    "source",
    "split",
    "generator",
}
PAGE_ROWS, PAGES_AT_ONCE = 100, 5
PAGES = 10


@dataclass(frozen=True, kw_only=True)
class Source:
    config: str
    split: str
    columns: list[Column]
    chosen: dict
    rows: tuple[tuple[str, dict], ...]
    size: int
    whole: dict[str, Counted]
    first: dict

    @property
    def every(self) -> bool:
        return 0 < self.size <= len(self.rows)


def _said(source: Source, chosen: dict) -> tuple[list[tuple[Read, list[dict]]], list[str]]:
    """The rows that hold an answer, each with its messages up to it, and why each of the others doesn't."""
    known, found, problems = {column.name: column for column in source.columns}, [], []
    for place, row in source.rows:
        try:
            said = columns.messages(row, known, chosen)
        except Unreadable as error:
            problems.append(str(error))
            continue
        held = Conversation(id=place, messages=said)
        messages = [vars(message) for message in held.messages]
        places = share.answers_in(messages)
        if not places:
            problems.append("It holds no answer")
            continue
        before = [m.text for m in held.messages[: places[0]] if m.role != "system"]
        message = str(row.get(chosen[QUESTION]) or "").strip() if chosen[QUESTION] else before[-1]
        if chosen[MESSAGES] and chosen[MORE]:
            message = next(
                m.text for m in columns.messages(row, known, {**chosen, MORE: []}) if m.role == "user"
            )
        answer = held.messages[places[0]].text.strip()
        read = Read(message=message, asked="\n".join(before), answer=answer)
        found.append((read, messages[: places[0] + 1]))
    return found, problems


def _read(source: Source, chosen: dict) -> tuple[list[Read], list[str]]:
    """The rows that can be learned, and why each of the others can't."""
    found, problems = _said(source, chosen)
    fit = share.that_fit([messages for _, messages in found], drops.SYSTEM_TOKENS_GUESSED)
    kept = [read for (read, _), fits in zip(found, fit, strict=True) if fits]
    return kept, [*problems, *[teach.TOO_LONG] * (len(found) - len(kept))]


def _candidates(source: Source) -> list[dict]:
    """The columns that could be the answer: the usual ones first, then those that hold a few labels."""
    first = source.chosen
    if first[MESSAGES] or first[CHOICES] or not first[QUESTION] or not first[ANSWER]:
        return [first]
    taken = {first[QUESTION], first[ANSWER], *first[MORE], first[SYSTEM]}
    left = [c for c in source.columns if c.name not in taken and c.kind in (TEXT, LABEL, NUMBER)]
    same = {f"{first[ANSWER]}_text", first[ANSWER].removesuffix("_text")}
    left = [
        column for column in left if column.name not in same and column.name.casefold() not in ABOUT_THE_ROW
    ]
    usual = [column.name for column in left if column.name.casefold() in columns.ANSWERS]
    few = [
        column.name
        for column in left
        if column.name not in usual
        and column.name in source.whole
        and 2 <= len(source.whole[column.name].values) <= usecase.MOST_LABELS
    ]
    names = [first[ANSWER], *usual, *few][:MOST_ANSWERS]
    return [{**first, ANSWER: name} for name in names]


def _counted(source: Source, chosen: dict, rows: list[Read]) -> Counted | None:
    """How many rows have each label on the whole, written as the model would learn them. None when every row
    was read, when nobody counted them, or when the count doesn't cover the answers that were read."""
    column = next((c for c in source.columns if c.name == chosen[ANSWER]), None)
    whole = source.whole.get(chosen[ANSWER])
    if source.every or column is None or whole is None or not whole.values or chosen[CHOICES]:
        return None
    held: dict[str, int] = defaultdict(int)
    for name, count in whole.values.items():
        if column.kind == LABEL:
            said = name.replace("_", " ").strip()
        elif column.kind == NUMBER and name in ("True", "False"):
            said = "yes" if name == "True" else "no"
        else:
            said = name.strip()
        if said:
            held[said] += count
    if not {normalise(row.answer) for row in rows} <= {normalise(name) for name in held}:
        return None
    return Counted(values=dict(held), rows=whole.rows, whole=whole.whole)


def one(source: Source, chosen: dict) -> tuple[dict, list[Read], Held]:
    rows, problems = _read(source, chosen)
    counted = _counted(source, chosen, rows)
    held = Held(
        rows=rows,
        problems=problems,
        read=len(source.rows),
        every=source.every,
        choices=bool(chosen[CHOICES]),
        labels=counted,
    )
    answer, kept = teach.answer_of(teach.prepared(held))
    told = {"column": chosen[MESSAGES] or chosen[ANSWER], "chosen": chosen, "read": len(source.rows)}
    return {**told, **answer}, kept, held


def _finer(answers: list[dict], source: Source) -> None:
    """A second list of labels is "finer" only when each of its labels belongs to one label of the first."""
    sorts = [answer for answer in answers if answer["goal"] == "sort"]
    for small in sorts:
        for large in sorts:
            if len(large["hills"]) <= len(small["hills"]):
                continue
            above = defaultdict(set)
            for _, row in source.rows:
                above[str(row.get(large["column"]))].add(str(row.get(small["column"])))
            if all(len(names) == 1 for names in above.values()):
                large["says"] = f"One of {len(large['hills'])} finer labels"
                break


def first_of(column: Column, row: dict) -> str:
    """What the first row holds, on one line. The name of a label, not its number."""
    held = row.get(column.name)
    if column.kind == LABEL and isinstance(held, int) and 0 <= held < len(column.labels):
        held = column.labels[held]
    if held is None:
        return ""
    said = held if isinstance(held, str) else json.dumps(held, ensure_ascii=False)
    return teach.cut(said, FIRST_CHARS)


def made(source: Source, named: str) -> dict:
    """The summary from what was read. The same for every source, and nothing here reaches the network."""
    refusal = columns.refusal(source.columns, source.chosen)
    told = {
        "columns": [
            {"name": column.name, "kind": column.kind, "first": first_of(column, source.first)}
            for column in source.columns
        ],
        "chosen": source.chosen,
        "rows": source.size,
        "stop": refusal,
    }
    if refusal:
        return {**told, "examples": source.size, "few": False, "answers": [], "languages": [], "watch": []}
    answers, messages, first, size = [], [], [], {}
    for chosen in _candidates(source):
        if columns.refusal(source.columns, chosen):
            continue
        answer, rows, held = one(source, chosen)
        if answers and (answer["stop"] or len(rows) < len(source.rows) / 2):
            continue
        if answers and chosen[ANSWER].casefold() not in columns.ANSWERS:
            if answer["kind"] != usecase.LABELS:
                continue
            answer["says"] = f"{answer['says']}, {chosen[ANSWER].replace('_', ' ')}"
        answers.append(answer)
        size = size or teach.size_of(source.size, held)
        messages = messages or [row.message for row in rows]
        first = first or rows
    _finer(answers, source)
    spoken = [named] if named else watch.languages(messages)
    texts = [f"{row.message}\n{row.answer}" for row in first]
    notes = [size["repeats"], watch.private(texts), watch.crude(texts)]
    if len(spoken) > 1:
        notes.append(f"{' and '.join(spoken)} are mixed together: the model learns them all")
    told |= {"examples": size["examples"], "few": size["few"]}
    return {**told, "answers": answers, "languages": spoken, "watch": [note for note in notes if note]}


def _rows(about: dict, source: Source, wanted: tuple[str, ...]) -> tuple[tuple[str, dict], ...]:
    """The rows an import would draw, or, when the files are too heavy to open a page, some of ten places."""
    name = about["id"]
    files = hub._files(name, source.config, source.split)
    if sum(entry["size"] for entry in files) <= HUB_WHOLE_BYTES:
        return hub.sample(name, source.config, source.split, wanted, HUB_ROWS, about["revision"]).rows
    return pages_of(name, source, wanted, PAGES)


def pages_of(name: str, source: Source, wanted: tuple[str, ...], most: int) -> tuple[tuple[str, dict], ...]:
    """A hundred rows from each of `most` places, spread over the whole part."""
    starts = [place * max(PAGE_ROWS, source.size // most) for place in range(most)]

    def page(start: int) -> list[tuple[str, dict]]:
        asked = {"config": source.config, "split": source.split, "offset": start, "length": PAGE_ROWS}
        told = hub._json(f"{hub.VIEWER}/rows", dataset=name, **asked)
        whole = [entry for entry in told["rows"] if not entry.get("truncated_cells")]
        return [
            (f"row-{entry['row_idx']}", {key: entry["row"].get(key) for key in wanted}) for entry in whole
        ]

    with ThreadPoolExecutor(PAGES_AT_ONCE) as pool:
        pages = list(pool.map(page, [start for start in starts if start < source.size]))
    return tuple(page[place] for place in range(PAGE_ROWS) for page in pages if place < len(page))


def place_in(about: dict, config: str, split: str) -> tuple[str, str]:
    """The part asked for, or the first one. Nothing when the parts are languages to choose from."""
    parts = {part["name"]: [entry["name"] for entry in part["splits"]] for part in about["parts"]}
    many = len(parts) > 1 and (" and " in about["languages"] or about["languages"].endswith(" languages"))
    if not config and many:
        return "", ""
    config = config or next(iter(parts))
    if config not in parts:
        raise StudioError(f"{about['id']} has no part named {config}")
    split = split or ("train" if "train" in parts[config] else parts[config][0])
    if split not in parts[config]:
        raise StudioError(f"{about['id']} has no part named {config}, {split}")
    return config, split


def source_of(about: dict, config: str, split: str, chosen: dict | None, places: int = 0) -> Source:
    """The rows of the page, or a few of them from `places` places when only one line is made."""
    size = next(
        entry["rows"]
        for part in about["parts"]
        if part["name"] == config
        for entry in part["splits"]
        if entry["name"] == split
    )
    with ThreadPoolExecutor(2) as pool:
        asked = pool.submit(counts.of_the_whole, about["id"], config, split)
        found, first = hub.columns_and_row(about["id"], config, split)
        whole = asked.result()
    chosen = chosen or columns.guess(found)
    source = Source(
        config=config, split=split, columns=found, chosen=chosen, rows=(), size=size, whole=whole, first=first
    )
    if columns.refusal(found, chosen):
        return source
    wanted = dict.fromkeys(name for one in _candidates(source) for name in columns.used(one))
    asked = tuple(wanted)
    rows = pages_of(about["id"], source, asked, places) if places else _rows(about, source, asked)
    return replace(source, rows=rows)


def same_as(source: Source) -> str:
    """Two datasets share it when they have as many rows, and the same message and answer in each row
    that was read. The places read depend only on the number of rows, so a copy is read at the same ones."""
    held = sorted((row.asked, row.answer) for row, _ in _said(source, source.chosen)[0])
    return hashlib.sha256(json.dumps([source.size, held]).encode()).hexdigest()[:32] if held else ""


def file_for(paths: Paths, *asked: object) -> Path:
    key = hashlib.sha256(json.dumps([VERSION, *asked], sort_keys=True).encode()).hexdigest()[:32]
    return paths.datasets / f"{key}.json"


def keep(paths: Paths, file: Path, held: dict) -> None:
    """The oldest ones go, so that this folder never grows without end."""
    paths.datasets.mkdir(mode=0o700, exist_ok=True)
    partial = file.with_suffix(".part")
    partial.write_text(json.dumps(held, ensure_ascii=False), encoding="utf-8")
    partial.replace(file)
    old = sorted(paths.datasets.glob("*.json"), key=lambda one: one.stat().st_mtime, reverse=True)
    for one in old[MOST_KEPT:]:
        one.unlink(missing_ok=True)


def _amounts(answer: dict, rows: int, examples: int) -> list[int]:
    """How many rows can be asked for: up to all of them, or to all those of the labels that are kept. An
    amount that the examples can't fill is not offered."""
    if answer["keeps"]:
        kept = sum(hill["count"] for hill in answer["hills"])
        rows = round(rows * kept / answer["counted"]["rows"])
    most = min(rows, HUB_ROWS)
    return sorted({*(amount for amount in AMOUNTS if amount < min(most, examples)), most})


def _page(about: dict, config: str, split: str, summary: dict) -> dict:
    splits = next(part["splits"] for part in about["parts"] if part["name"] == config)
    rows = {entry["name"]: entry["rows"] for entry in splits}
    tests = [name for name in hub.test_splits(splits, split) if rows[name] >= LEAST_TEST]
    for answer in summary["answers"]:
        answer["amounts"] = _amounts(answer, summary["rows"], summary["examples"])
    return {
        "about": about,
        "config": config,
        "split": split,
        "summary": summary,
        "tests": tests,
        "offline": False,
    }


def of(paths: Paths, dataset: str, config: str = "", split: str = "", chosen: dict | None = None) -> dict:
    """The page of one dataset. A second look reads its rows from this Mac, unless the dataset has changed,
    and the whole page when there is no connection."""
    name = hub._known(dataset)
    file = file_for(paths, name, config, split, chosen)
    held = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
    try:
        about = {**hub.about(name), "most_rows": HUB_ROWS}
    except hub.Unreachable:
        if held is None:
            raise
        return {**held, "offline": True}
    if held and held["about"]["revision"] == about["revision"]:
        return {**held, "about": about}
    empty = {"summary": None, "tests": [], "offline": False}
    if about["problem"]:
        return {"about": about, "config": "", "split": "", **empty}
    config, split = place_in(about, config, split)
    if not config:
        return {"about": about, "config": "", "split": "", **empty}
    label = next(part["label"] for part in about["parts"] if part["name"] == config)
    language = label.split(", ")[-1]
    source = source_of(about, config, split, chosen or shelf.columns_for(name, config, split))
    summary = made(source, language if language in hub.LANGUAGES.values() else "")
    page = _page(about, config, split, summary)
    keep(paths, file, page)
    return page
