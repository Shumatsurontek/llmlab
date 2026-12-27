"""What Saphira's answer can fill in or draw: the settings of a next run with a reason for each, and what one
version gained and lost. She chooses the settings and the version. Every number comes from the studio."""

from __future__ import annotations

import json
import sqlite3
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from studio import catalogue, examples, library, measure, tools
from studio.errors import StudioError
from studio.judging.rules import checked
from studio.limits import REASON_CHARS
from studio.projects import Project
from studio.settings import STARTING_SETTINGS

FRENCH = "belebele"
NOT_MEASURED = {
    False: "Conversation, long texts, code and French.",
    True: "Conversation, long texts and code.",
}
NOTHING_LOST = " No sure loss, on what was measured. {unseen}."
OLD_WAY = " Measured the old way, each question asked once."
SETTINGS_APART = {
    "epochs": "its passes",
    "batch_size": "its batch size",
    "gpu": "its machine",
    "noise": "its noise",
    "seed": "its seed",
    "keep": "the step it kept",
    "checks": "how often it was checked during training",
}
METHOD_SETTINGS = ("learning_rate", "lora_rank")
Why = Annotated[str, Field(max_length=REASON_CHARS)]


class Reasons(BaseModel):
    """Why each setting has its value. An empty one gets the studio's own reason, and no other key exists."""

    model_config = ConfigDict(extra="forbid")

    model: Why
    method: Why
    new_examples: Why
    epochs: Why
    learning_rate: Why
    lora_rank: Why


def filled(wanted, *, trained: dict[int, dict], new_examples: int) -> dict | None:
    """The values of the form, or None when the answer names a version that doesn't exist. What she leaves
    empty stays as in the version that the run follows."""
    number = wanted.follows or max(trained, default=0)
    before = trained.get(number)
    if number and before is None:
        return None
    model = wanted.model or (before["model"] if before else catalogue.DEFAULT_MODEL)
    method = wanted.method or (before["settings"]["method"] if before else STARTING_SETTINGS.method)
    if model not in {known.id for known in catalogue.MODELS}:
        return None
    return {
        "asks": wanted.asks.strip(),
        "follows": number or None,
        "data_version": before["data_version"] if before else None,
        "model": model,
        "method": method,
        "new_examples": new_examples,
        "focus": wanted.focus if new_examples else "",
        "epochs": wanted.epochs,
        "learning_rate": wanted.learning_rate,
        "lora_rank": wanted.lora_rank,
        "reasons": {name: why.strip() for name, why in wanted.reasons.model_dump().items()},
        "notes": [],
    }


def read(connection: sqlite3.Connection, project: Project, turn_id: str, *, writer: str) -> dict:
    """The run that one answer filled in, to open it in the form."""
    row = connection.execute(
        "SELECT u.button FROM turns u JOIN talks t ON t.id = u.talk_id WHERE u.id = ? AND t.project = ?",
        (turn_id, project.id),
    ).fetchone()
    run = (json.loads(row["button"]) or {}).get("run") if row else None
    if run is None:
        raise StudioError("Saphira filled in no run here")
    return {**run, "same_examples": _same_examples(connection, project, run["data_version"], writer=writer)}


def _same_examples(
    connection: sqlite3.Connection, project: Project, version: int | None, *, writer: str
) -> bool:
    """Whether the examples ready today are the ones of this set. Those that the set left out don't count."""
    if version is None:
        return False
    used = {
        (row["question"], row["answer"]) for row in library.data_version(connection, project, version)["rows"]
    }
    ready = [
        row
        for status in ("approved", "pending")
        for row in examples.pool(connection, project.id, writer=writer, status=status)
    ]
    asked = {question for question, _ in used}
    return used == {(row["question"], row["answer"]) for row in ready if row["question"] in asked} and len(
        {row["question"] for row in ready} - asked
    ) <= _left_out(connection, project, version)


def _left_out(connection: sqlite3.Connection, project: Project, version: int) -> int:
    """How many approved examples the approval of this set left out, because they were too close to a test."""
    rows = connection.execute(
        """SELECT s.outputs FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE p.project = ? AND s.name = 'approve' AND s.status = 'done'""",
        (project.id,),
    ).fetchall()
    found = [json.loads(row["outputs"]) for row in rows]
    return max((data.get("left_out", 0) for data in found if data["version"] == version), default=0)


def _likely(low: float, high: float) -> str:
    if low < 0 < high:
        return (
            f"The true gap is likely between {measure.points(low)} behind and {measure.points(high)} ahead."
        )
    near, far = sorted((abs(low), abs(high)))
    if measure.in_points(near) == "0":
        return f"The true gap is likely up to {measure.points(far)}."
    return f"The true gap is likely between {measure.in_points(near)} and {measure.in_points(far)} points."


def _title(gap: dict) -> str:
    if not gap["certain"]:
        return "Could be chance"
    return "Real gain" if gap["gain"] > 0 else "Real loss"


def _side(score: float, low: float, high: float) -> dict:
    return {"score": score, "low": low, "high": high}


def reading(desk: tools.Desk, version: int) -> dict | None:
    """What one version gained and lost, in numbers and in words. None when there is nothing to compare."""
    project, line = desk.project, desk.trained().get(version)
    if line is None:
        return None
    main = next(test for test in project.tests if test.id == project.main_test)
    metric, verdict, own = project.main_metric, line["verdicts"].get(main.id), line["tests"].get(main.id)
    rows, task, game = [], None, library.game_of(project)
    if verdict is not None:
        best = next(
            other
            for other in desk.lines()
            if other["kind"] == verdict["best"] and other["model"] == line["model"]
        )["tests"][main.id]
        gap = verdict["versus"]
        task = {
            "name": main.name,
            "questions": len(main.rows),
            "before": _side(best["metrics"][metric], best["low"], best["high"]),
            "after": _side(own["metrics"][metric], own["low"], own["high"]),
        }
        place = "behind" if gap["gain"] < 0 else "ahead of"
        said = (
            f"{measure.points(gap['gain'])} {place} the best prompt"
            if gap["certain"] or measure.whole(gap["gain"])
            else "Level with the best prompt"
        )
        test = "" if game is None else f", on the {measure.lower(main.name)}"
        where = f" {measure.CHOSEN_ON_TEST}." if verdict["chosen_on"] == measure.ON_TEST else ""
        rows.append(
            {"title": _title(gap), "text": f"{said}{test}. {_likely(gap['low'], gap['high'])}{where}"}
        )
    elif main.id in line["so_far"]:
        test = "" if game is None else f" That is on the {measure.lower(main.name)}."
        rows.append({"title": "Not compared yet", "text": f"{line['so_far'][main.id]}.{test}"})
    if game is not None:
        rows.insert(0, {"title": "Whole games", "text": f"{line['games']['said']}."})
        task = _played(line, game["id"]) if line["games"]["played"] else None
    general = _general(desk, line)
    rows.append(
        general.pop("row")
        if general
        else {
            "title": "Not known",
            "text": f"{line['label']} hasn't answered the general questions. Its other abilities could have "
            "fallen.",
        }
    )
    rows += _elsewhere(line, apart={measure.GENERAL_TEST, game and game["id"]})
    taken = {one["id"] for one in line["outside"]}
    rows.append({"title": "Not measured", "text": NOT_MEASURED[FRENCH in taken]})
    if line["lost"]:
        rows.append({"title": "Cause", "text": _cause(desk, line)})
    if task and main.caution:
        rows.append({"title": "The test", "text": main.caution})
    if task and line["flattered"]:
        rows.append({"title": "Its score", "text": line["flattered"]})
    if task and project.ruled and not (project.check or {}).get("ok"):
        rows.append({"title": "The judge", "text": f"{checked(project.check)}."})
    return {"version": version, "task": task, "general": general, "rows": rows}


def _played(line: dict, name: str) -> dict:
    """The whole games of a version, drawn like a test."""
    game = next(one for one in line["outside"] if one["id"] == name)
    before, after = game["ranges"]
    return {
        "name": game["name"],
        "questions": game["questions"],
        "before": _side(game["before"], *before),
        "after": _side(game["after"], *after),
    }


def _general(desk: tools.Desk, line: dict) -> dict | None:
    told = next((one for one in line["outside"] if one["id"] == measure.GENERAL_TEST), None)
    if told is None:
        return None
    gap, (before, after) = told["gap"], told["ranges"]
    low, high = after
    if gap["certain"]:
        guessing = low <= measure.GENERAL_GUESSING <= high
        text = f"{measure.points(gap['gain'])} {'down' if gap['gain'] < 0 else 'up'} on general questions"
        text += ", close to guessing." if gap["gain"] < 0 and guessing else "."
    elif measure.whole(gap["gain"]):
        side = "lower" if gap["gain"] < 0 else "higher"
        text = f"{measure.points(gap['gain'])} {side} on general questions."
    else:
        text = "Level on general questions."
    if not gap["certain"] and not line["lost"]:
        text += NOTHING_LOST.format(unseen=measure.unseen(gap["detectable"]))
    if told["once"]:
        text += OLD_WAY
    return {
        "questions": len(measure.general_rows(desk.paths.projects)),
        "guessing": measure.GENERAL_GUESSING,
        "before": _side(told["before"], *before),
        "after": _side(told["after"], low, high),
        "row": {"title": _title(gap), "text": text},
    }


def _elsewhere(line: dict, *, apart: set[str | None]) -> list[dict]:
    """The public benchmarks that surely moved, each with its two scores."""
    whole = measure.whole
    return [
        {
            "title": _title(one["gap"]),
            "text": f"{one['name']} scored {'lower' if one['gap']['gain'] < 0 else 'higher'}.{OLD_WAY}"
            if one["once"]
            else f"{one['name']} {'fell' if one['gap']['gain'] < 0 else 'rose'} "
            f"from {whole(one['before'])}% to {whole(one['after'])}%.",
        }
        for one in line["outside"]
        if one["gap"]["certain"] and one["id"] not in apart
    ]


def _cause(desk: tools.Desk, line: dict) -> str:
    """A cause is only suggested by a version that took the same benchmarks, asked the same way, differs in
    one thing and shows no sure loss."""
    asked = {(one["id"], one["once"]) for one in line["outside"] if one["id"] in line["lost"]["ids"]}
    spared = [
        other
        for other in desk.trained().values()
        if other["lost"] is None and asked <= {(one["id"], one["once"]) for one in other["outside"]}
    ]
    if not spared:
        return (
            "Not proven: no other version is known to score as well as its original there, so there is "
            "nothing to compare with."
        )
    nearest = min(spared, key=lambda other: (len(_apart(line, other)), -other["version"]))
    apart, name = _apart(line, nearest), nearest["label"].lower()
    if len(apart) == 1:
        return (
            f"It could be {apart[0]}: {name} differs by nothing else, and shows no sure loss. One run of "
            "each isn't a proof."
        )
    if not apart:
        return f"Not proven: {name} has the same settings and shows no sure loss."
    return f"Not proven: {name} shows no sure loss, but differs by {', '.join(apart[:-1])} and {apart[-1]}."


def _apart(line: dict, other: dict) -> list[str]:
    ours, theirs = line["settings"], other["settings"]
    found = ["its model"] if line["model"] != other["model"] else []
    if ours["method"] != theirs["method"]:
        found.append("its method")
    elif any(ours[name] != theirs[name] for name in METHOD_SETTINGS):
        found.append("its learning rate or rank")
    if line["data_version"] != other["data_version"]:
        found.append("its examples")
    return found + [said for name, said in SETTINGS_APART.items() if ours[name] != theirs[name]]
