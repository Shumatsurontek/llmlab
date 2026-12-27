"""One line of the results: a real example of a dataset, or why the studio can't use it as it is."""

from __future__ import annotations

import json

from studio import hub
from studio.bring import chosen as shelf
from studio.bring import summary
from studio.config import Paths
from studio.errors import StudioError
from studio.traces.columns import READABLE

PLACES = 2
FEW, NO_LICENCE = "Few examples", "No licence"
TO_CHOOSE, NOTHING, UNREADABLE = "Its columns have to be chosen", "No answer to learn", "Can't be read"
TERMS, SILENT = "Asks you to accept its terms", "Hugging Face didn't answer"
SHORT_ANSWER, READABLE_MESSAGE = 300, range(12, 200)


def _refused(name: str, why: str, columns: tuple[str, ...] = ()) -> dict:
    """`columns` are those to choose from, when that is all the dataset needs."""
    return {"dataset": name, "why": why, "columns": list(columns), "line": None}


def _part(about: dict, language: str) -> str:
    """The part in the language that was asked for, or in English. The page asks when neither is there."""
    for wanted in dict.fromkeys((language, "English")):
        for part in about["parts"]:
            if wanted and part["label"].endswith(f", {wanted}"):
                return part["name"]
    return about["parts"][0]["name"]


def _to_choose(name: str, page: dict) -> dict:
    readable = tuple(entry["name"] for entry in page["columns"] if entry["kind"] in READABLE)
    return _refused(name, TO_CHOOSE, readable) if len(readable) > 1 else _refused(name, NOTHING)


def _example(answer: dict) -> dict:
    """The first one that is easy to read, and never one that the page of the dataset wouldn't show."""
    easy = [
        row
        for row in answer["examples"]
        if len(row["message"]) in READABLE_MESSAGE and len(row["answer"]) <= SHORT_ANSWER
    ]
    return (easy or answer["examples"])[0]


def _made(about: dict, language: str) -> dict:
    name = about["id"]
    config, split = summary.place_in(about, _part(about, language), "")
    source = summary.source_of(about, config, split, shelf.columns_for(name, config, split), PLACES)
    made = summary.made(source, "")
    if made["stop"]:
        return _to_choose(name, made)
    answer = made["answers"][0]
    if answer["stop"] or not answer["examples"]:
        return _refused(name, answer["stop"] or NOTHING)
    row = _example(answer)
    line = {
        "config": config if len(about["parts"]) > 1 else "",
        "says": answer["says"],
        "hills": [] if answer["one_kind"] else [hill["count"] for hill in answer["hills"]],
        "rows": made["examples"],
        "same": summary.same_as(source),
        "message": row["message"],
        "answer": row["answer"],
        "care": [
            *([about["licence"]["short"]] if about["licence"]["care"] else []),
            *([FEW] if made["few"] else []),
        ],
    }
    return {"dataset": name, "why": "", "columns": [], "line": line}


def of(paths: Paths, dataset: str, language: str) -> dict:
    name = hub._known(dataset)
    try:
        about = hub.about(name)
        if about["problem"]:
            return _refused(name, TERMS if about["gated"] else UNREADABLE)
        if not about["licence"]["name"]:
            return _refused(name, NO_LICENCE)
        file = summary.file_for(paths, "line", name, language, about["revision"])
        if file.is_file():
            return json.loads(file.read_text(encoding="utf-8"))
        made = _made(about, language)
    except hub.Unreachable:
        return _refused(name, SILENT)
    except StudioError:
        return _refused(name, UNREADABLE)
    summary.keep(paths, file, made)
    return made
