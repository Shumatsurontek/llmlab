"""One dataset of Hugging Face before anything is taken: what a model would learn from it, how much there is,
and what to watch. `teach` does the counting, the same for every source.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

from studio import hub, hub_rows
from studio.bring import chosen as shelf
from studio.bring import counts, selection, teach, watch
from studio.bring.counts import Counted
from studio.bring.files import write_whole
from studio.bring.selection import Facet, Row, Selection
from studio.bring.teach import Held, Read
from studio.bring.training import Advisor
from studio.checks import normalise
from studio.config import Paths
from studio.errors import StudioError
from studio.limits import HUB_ROWS, HUB_WHOLE_BYTES, LEAST_TEST
from studio.traces import columns, usecase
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

VERSION = 13
MOST_KEPT = 120
MOST_LOOKED_AT = 2_000
MOST_ANSWERS = 4
FIRST_CHARS = 200
FIRST_ROWS = 3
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
PIECE_ROWS = 25
PAGES = 10
READY_HELD, SOURCES_HELD = 4, 2
ABOUT_SECONDS = 60


@dataclass(frozen=True, kw_only=True, eq=False)
class Source:
    config: str
    split: str
    columns: list[Column]
    chosen: dict
    rows: tuple[tuple[str, dict], ...]
    size: int
    whole: dict[str, Counted]
    first: dict
    firsts: tuple[dict, ...] = ()
    lost: int = 0

    @property
    def every(self) -> bool:
        return 0 < self.size <= len(self.rows) + self.lost


@lru_cache(maxsize=READY_HELD)
def _ready(source: Source, chosen: str) -> tuple[list[Row], list[Facet]]:
    return selection.prepared(source.columns, json.loads(chosen), source.rows)


def ready(source: Source, chosen: dict) -> tuple[list[Row], list[Facet]]:
    """The rows with their tokens and the columns that sort them, counted once while the person chooses."""
    return _ready(source, _written(chosen))


def _written(chosen: dict) -> str:
    return json.dumps(chosen, sort_keys=True)


@lru_cache(maxsize=READY_HELD)
def _reads(source: Source, chosen: str, thoughts: bool) -> dict[str, Read]:
    """The rows already shown with these columns, by place: filled by `_read` as the selection grows."""
    return {}


def _read(source: Source, chosen: dict, rows: list[Row], thoughts: bool) -> list[Read]:
    held = _reads(source, _written(chosen), thoughts)
    for row in rows:
        if row.place not in held:
            held[row.place] = _as_read(source, chosen, row, thoughts)
    return [held[row.place] for row in rows]


def _as_read(source: Source, chosen: dict, row: Row, thoughts: bool) -> Read:
    held = row.said(thoughts)
    said = held.messages
    before = [message.text for message in said[:-1] if message.role != "system"]
    message = str(row.row.get(chosen[QUESTION]) or "").strip() if chosen[QUESTION] else before[-1]
    if chosen[MESSAGES] and chosen[MORE]:
        known = {column.name: column for column in source.columns}
        alone = columns.messages(row.row, known, {**chosen, MORE: []})
        message = next(m.text for m in alone if m.role == "user")
    return Read(message=message, asked="\n".join(before), answer=said[-1].text.strip(), said=held.key)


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


def one(
    source: Source, chosen: dict, asked: Selection | None = None, advisor: Advisor | None = None
) -> tuple[dict, list[Read], Held, Selection]:
    """What one answer would teach, from the rows that are kept, and the selection once settled. Without a
    selection every row is taken as it is written."""
    rows, sorting = ready(source, chosen)
    settled = selection.EVERY_ROW
    if asked is not None:
        known = {facet.column for facet in sorting}
        here = {name: values for name, values in asked.keep.items() if name in known}
        asked = replace(asked, keep=here)
        settled = selection.settled(asked, sorting, rows, **({"suits": advisor.suits} if advisor else {}))
    matching = [row for row in rows if selection.matches(row, settled)]
    problems = [selection.problem_of(row, settled) for row in matching]
    fit = [row for row, problem in zip(matching, problems, strict=True) if not problem]
    reads = _read(source, chosen, fit, settled.thoughts)
    held = Held(
        rows=reads,
        problems=[*filter(None, problems), *[teach.TOO_LONG] * source.lost],
        read=len(matching) + source.lost,
        every=source.every,
        choices=bool(chosen[CHOICES]),
        labels=None if len(matching) < len(rows) else _counted(source, chosen, reads),
    )
    answer, kept = teach.answer_of(teach.prepared(held))
    told = {"column": chosen[MESSAGES] or chosen[ANSWER], "chosen": chosen, "read": len(source.rows)}
    return {**told, **answer}, kept, held, settled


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
    """What a row holds, on one line. The name of a label, not its number."""
    held = row.get(column.name)
    if column.kind == LABEL and isinstance(held, int) and 0 <= held < len(column.labels):
        held = column.labels[held]
    if held is None:
        return ""
    said = held if isinstance(held, str) else json.dumps(held, ensure_ascii=False)
    return teach.cut(said, FIRST_CHARS)


def made(source: Source, named: str, asked: Selection | None = None, advisor: Advisor | None = None) -> dict:
    """The summary from what was read. The same for every source, and nothing here reaches the network."""
    refusal = columns.refusal(source.columns, source.chosen)
    told = {
        "columns": [
            {
                "name": column.name,
                "kind": column.kind,
                "firsts": [first_of(column, row) for row in source.firsts or (source.first,)],
            }
            for column in source.columns
        ],
        "chosen": source.chosen,
        "rows": source.size,
        "stop": refusal,
        "selection": None,
    }
    if refusal:
        return {**told, "examples": source.size, "few": False, "answers": [], "languages": [], "watch": []}
    answers, messages, first, size = [], [], [], {}
    for chosen in _candidates(source):
        if columns.refusal(source.columns, chosen):
            continue
        answer, rows, held, settled = one(source, chosen, asked, advisor)
        if answers and (answer["stop"] or len(rows) < held.read / 2):
            continue
        if answers and chosen[ANSWER].casefold() not in columns.ANSWERS:
            if answer["kind"] != usecase.LABELS:
                continue
            answer["says"] = f"{answer['says']}, {chosen[ANSWER].replace('_', ' ')}"
        answers.append(answer)
        if not size:
            size = teach.size_of(held.before if held.every else _reach(source, held), held)
            if asked is not None:
                told["selection"] = _selected(source, chosen, settled, answer, advisor)
        messages = messages or [row.message for row in rows]
        first = first or rows
    _finer(answers, source)
    spoken = [named] if named else watch.languages(messages)
    looked = first[:: 1 + len(first) // MOST_LOOKED_AT]
    notes = [
        *_one_side(source),
        size["repeats"],
        watch.private([row.private for row in looked]),
        watch.crude([row.crude for row in looked]),
    ]
    if len(spoken) > 1:
        notes.append(f"{' and '.join(spoken)} are mixed together: the model learns them all")
    told |= {"examples": size["examples"], "few": size["few"]}
    return {**told, "answers": answers, "languages": spoken, "watch": [note for note in notes if note]}


def _reach(source: Source, held: Held) -> int:
    """How many rows like those kept the whole part should hold, when only some of its rows were read."""
    return round(source.size * held.read / max(1, len(source.rows) + source.lost))


def _one_side(source: Source) -> list[str]:
    """Pairs of a better and a worse answer teach the better one, as any other answer."""
    names = {column.name.casefold() for column in source.columns}
    used = {name.casefold() for name in columns.used(source.chosen)}
    if not names >= selection.PAIR or "chosen" not in used:
        return []
    return ["It learns from the chosen answer only. The rejected one isn't used"]


def _selected(
    source: Source, chosen: dict, settled: Selection, answer: dict, advisor: Advisor | None
) -> dict:
    """The choices of the page, with what each one would bring. A list of labels has no good or bad row. A
    limit that no machine has the memory for isn't offered."""
    rows, sorting = ready(source, chosen)
    told = selection.told(rows, sorting, settled, source.lost)
    told |= {"whole": source.every, "asks": "" if answer["goal"] == "sort" else told["asks"]}
    if advisor is None:
        return {**told, "training": None, "take": 0, "every": None}
    asked = {limit: replace(settled, tokens=limit) for limit in selection.LIMITS}
    told["limits"] = [
        limit
        for limit in told["limits"]
        if limit["tokens"] == settled.tokens
        or advisor.holds(asked[limit["tokens"]], selection.kept(rows, asked[limit["tokens"]]))
    ]
    kept = selection.kept(rows, settled)
    if not kept:
        return {**told, "training": None, "take": 0, "every": None}
    amounts = _up_to(most_of(told))
    take = advisor.starts_on(settled, kept, amounts)
    every = advisor.advised(settled, kept, amounts[-1]) if take < amounts[-1] else None
    told |= {"take": take, "every": every and {"rows": amounts[-1], **every}}
    return {**told, "training": advisor.advised(settled, kept, take)}


def _up_to(most: int) -> list[int]:
    """The amounts that a person can take, up to all the rows or to what one import takes."""
    most = max(1, min(most, HUB_ROWS))
    return [*(amount for amount in AMOUNTS if amount < most), most]


def most_of(told: dict) -> int:
    """How many rows an import should find among those that it draws, which are all of them when few."""
    if told["whole"]:
        return told["examples"]
    return round(hub.MOST_DRAWN * told["examples"] / max(1, told["read"]))


def _rows(about: dict, source: Source, wanted: tuple[str, ...], kept_in: Path | None) -> Source:
    """The rows an import would draw, or, when the files are too heavy to open a page, some of ten places."""
    name = about["id"]
    files = hub._files(name, source.config, source.split)
    if sum(entry["size"] for entry in files) <= HUB_WHOLE_BYTES or source.size <= hub.MOST_DRAWN:
        drawn = hub.sample(
            name, source.config, source.split, wanted, hub.MOST_DRAWN, about["revision"], kept_in
        )
        return replace(source, rows=drawn.rows)

    def read() -> dict:
        found = pages_of(name, source, wanted, PAGES)
        return {"rows": [list(row) for row in found.rows], "lost": found.lost}

    place = ["pages", name, source.config, source.split, wanted, PAGES, source.size, about["revision"]]
    held = hub_rows.once(kept_in, place, read)
    return replace(source, rows=tuple((where, row) for where, row in held["rows"]), lost=held["lost"])


def pages_of(name: str, source: Source, wanted: tuple[str, ...], most: int) -> Source:
    """A hundred rows from each of `most` places, spread over the whole part. A page too heavy to be sent is
    asked for by pieces, and what is still too heavy counts as too long."""
    starts = [place * max(PAGE_ROWS, source.size // most) for place in range(most)]

    def ask(start: int, length: int) -> list[dict]:
        asked = {"config": source.config, "split": source.split, "offset": start, "length": length}
        return hub._json(f"{hub.VIEWER}/rows", dataset=name, **asked)["rows"]

    def page(start: int) -> tuple[list[tuple[str, dict]], int]:
        lost, found = 0, []
        try:
            found = ask(start, PAGE_ROWS)
        except hub.TooMuch:
            for piece in range(start, min(source.size, start + PAGE_ROWS), PIECE_ROWS):
                try:
                    found += ask(piece, PIECE_ROWS)
                except hub.TooMuch:
                    lost += min(PIECE_ROWS, source.size - piece)
        whole = [entry for entry in found if not entry.get("truncated_cells")]
        rows = [
            (f"row-{entry['row_idx']}", {key: entry["row"].get(key) for key in wanted}) for entry in whole
        ]
        return rows, lost + len(found) - len(whole)

    with ThreadPoolExecutor(PAGES_AT_ONCE) as pool:
        read = list(pool.map(page, [start for start in starts if start < source.size]))
    pages = [rows for rows, _ in read]
    rows = tuple(page[place] for place in range(PAGE_ROWS) for page in pages if place < len(page))
    return replace(source, rows=rows, lost=sum(lost for _, lost in read))


def place_in(about: dict, config: str, split: str) -> tuple[str, str]:
    """The part asked for, or the first one. Nothing when the parts are languages to choose from."""
    parts = {part["name"]: [entry["name"] for entry in part["splits"]] for part in about["parts"]}
    several = " and " in about["languages"] or about["languages"].endswith(" languages")
    many = several and sum(map(hub.names_a_language, parts)) > 1
    if not config and many:
        return "", ""
    config = config or next(iter(parts))
    if config not in parts:
        raise StudioError(f"{about['id']} has no part named {config}")
    split = split or ("train" if "train" in parts[config] else parts[config][0])
    if split not in parts[config]:
        raise StudioError(f"{about['id']} has no part named {config}, {split}")
    return config, split


def source_of(
    about: dict,
    config: str,
    split: str,
    chosen: dict | None,
    places: int = 0,
    kept_in: Path | None = None,
) -> Source:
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
        found, first = hub.first_rows(about["id"], config, split)
        whole = asked.result()
    chosen = chosen or columns.guess(found)
    source = Source(
        config=config,
        split=split,
        columns=found,
        chosen=chosen,
        rows=(),
        size=size,
        whole=whole,
        first=first[0]["row"],
        firsts=tuple(entry["row"] for entry in first[:FIRST_ROWS]),
    )
    if columns.refusal(found, chosen):
        return source
    wanted = dict.fromkeys(name for one in _candidates(source) for name in columns.used(one))
    sorting = selection.to_read(found, chosen, source.first, whole)
    other = [column.name for column in found if column.name == "rejected" and chosen[ANSWER] == "chosen"]
    asked = tuple(wanted | dict.fromkeys([*sorting, *other]))
    return pages_of(about["id"], source, asked, places) if places else _rows(about, source, asked, kept_in)


def same_as(source: Source) -> str:
    """Two datasets share it when they have as many rows, and the same message and answer in each row
    that was read. The places read depend only on the number of rows, so a copy is read at the same ones."""
    held = sorted(
        ("\n".join(m.text for m in said[:-1] if m.role != "system"), said[-1].text.strip())
        for said in (row.whole.messages for row in ready(source, source.chosen)[0] if row.whole)
    )
    return hashlib.sha256(json.dumps([source.size, held]).encode()).hexdigest()[:32] if held else ""


def file_for(paths: Paths, *asked: object) -> Path:
    key = hashlib.sha256(json.dumps([VERSION, *asked], sort_keys=True).encode()).hexdigest()[:32]
    return paths.datasets / f"{key}.json"


def _written_at(file: Path) -> float:
    try:
        return file.stat().st_mtime
    except FileNotFoundError:
        return 0.0


def keep(paths: Paths, file: Path, held: dict) -> None:
    """The oldest ones go, so that this folder never grows without end."""
    paths.datasets.mkdir(mode=0o700, exist_ok=True)
    write_whole(file, json.dumps(held, ensure_ascii=False))
    old = sorted(paths.datasets.glob("*.json"), key=_written_at, reverse=True)
    for one in old[MOST_KEPT:]:
        one.unlink(missing_ok=True)


def _amounts(answer: dict, summary: dict) -> list[int]:
    """How many examples can be asked for: up to all of them, or to all those of the labels that are kept.
    When only some rows were read, no more than what an import should find among those it draws."""
    most, chosen = summary["examples"], summary["selection"]
    if chosen and not chosen["whole"]:
        most = min(most, most_of(chosen))
    if answer["keeps"]:
        most = round(most * sum(hill["count"] for hill in answer["hills"]) / answer["counted"]["rows"])
    return _up_to(most)


def _tests(about: dict, config: str, split: str) -> list[str]:
    splits = next(part["splits"] for part in about["parts"] if part["name"] == config)
    rows = {entry["name"]: entry["rows"] for entry in splits}
    return [name for name in hub.test_splits(splits, split) if rows[name] >= LEAST_TEST]


def _page(about: dict, config: str, split: str, summary: dict) -> dict:
    for answer in summary["answers"]:
        answer["amounts"] = _amounts(answer, summary)
    return {
        "about": about,
        "config": config,
        "split": split,
        "summary": summary,
        "tests": _tests(about, config, split),
        "offline": False,
    }


@lru_cache(maxsize=SOURCES_HELD)
def _source(about: str, config: str, split: str, chosen: str, kept_in: Path) -> Source:
    """What was read of the last datasets, so that a change in the selection asks Hugging Face nothing."""
    told = json.loads(about)
    asked = json.loads(chosen) or shelf.columns_for(told["id"], config, split)
    return source_of(told, config, split, asked, kept_in=kept_in)


@lru_cache(maxsize=SOURCES_HELD)
def _about(name: str, _minute: int) -> dict:
    return _asked_about(name)


def _asked_about(name: str) -> dict:
    return {**hub.about(name), "most_rows": HUB_ROWS}


def _now() -> int:
    return int(time.monotonic() // ABOUT_SECONDS)


def of(
    paths: Paths,
    dataset: str,
    config: str = "",
    split: str = "",
    chosen: dict | None = None,
    selection: dict | None = None,
    advisor: Advisor | None = None,
) -> dict:
    """The page of one dataset, with the rows that `selection` keeps. A second look reads its rows from this
    Mac, unless the dataset has changed, and the whole page when there is no connection."""
    name = hub._known(dataset)
    asked = select(selection)
    file = file_for(paths, name, config, split, chosen, asdict(asked))
    held = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
    try:
        about = _about(name, _now()) if selection else _asked_about(name)
    except hub.Unreachable:
        if held is None:
            raise
        return {**held, "offline": True}
    stamp = advisor.stamp if advisor else []
    if held and held["about"]["revision"] == about["revision"] and held["stamp"] == stamp:
        return {**held, "about": about}
    empty = {"summary": None, "tests": [], "offline": False}
    if about["problem"]:
        return {"about": about, "config": "", "split": "", **empty}
    config, split = place_in(about, config, split)
    if not config:
        return {"about": about, "config": "", "split": "", **empty}
    label = next(part["label"] for part in about["parts"] if part["name"] == config)
    language = label.split(", ")[-1]
    told = json.dumps(about, sort_keys=True), json.dumps(chosen, sort_keys=True)
    source = _source(told[0], config, split, told[1], paths.dataset_rows)
    own_test = bool(_tests(about, config, split))
    advisor = replace(advisor, own_test=own_test) if advisor else None
    summary = made(source, language if language in hub.LANGUAGES.values() else "", asked, advisor)
    page = {**_page(about, config, split, summary), "stamp": stamp}
    keep(paths, file, page)
    return page


def select(asked: dict | None) -> Selection:
    """The choices as a page sends them. Without any, the studio's own."""
    if asked is None:
        return Selection()
    keep = {name: tuple(values) for name, values in asked["keep"].items()}
    return Selection(keep=keep, tokens=asked["tokens"], thoughts=asked["thoughts"])
