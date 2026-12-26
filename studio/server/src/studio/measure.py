"""What is measured: the original in several set-ups, the trained model, on every frozen test of a project."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from pathlib import Path

from studio import catalogue
from studio.db import dumps
from studio.errors import StepFailed
from studio.projects import Judge, Project, Test, read_lines

WANTED_FIRST = ("trained", "thinking", "examples", "grammar", "prompt", "original")
BASELINES = ("original", "prompt", "grammar", "examples", "thinking")
WITHOUT_THINKING = ("original", "prompt", "grammar", "examples")
TRAINED = "trained"
REFERENCE = "reference"
REFERENCE_LABEL = "Reference answers"
TRAINED_LABEL = "Trained"
COMPARED = "Compared by code, without a judge"
VARIANTS = (*BASELINES, TRAINED)
GENERAL_FILE = Path("checks") / "arc-easy.jsonl"
GENERAL_SHOWN_FILE = Path("checks") / "arc-easy-shown.jsonl"
GENERAL_TEST = "arc-easy"
GENERAL_NAME = "General questions"
GENERAL_NOTE = (
    "200 school science questions from ARC-Easy, with four choices. Both models first see the same 8 solved "
    "questions, so that neither loses points on the form of its answer. A fall means the model lost other "
    "abilities. It says nothing about conversation, long texts, code or French."
)
Z_95 = 1.96
Z_80 = 0.84
IMAGINED = 2
ASIDE_RULE = 2
FIRST_RULE = 1
HUB = Path.home() / ".cache" / "huggingface" / "hub"


def label(project: Project, name: str) -> str:
    fixed = {TRAINED: TRAINED_LABEL, REFERENCE: REFERENCE_LABEL}
    return fixed[name] if name in fixed else project.labels[name]


def variant(project: Project, name: str) -> dict:
    """How the model is used. The trained model gets no help: no example, no grammar and no thinking."""
    assert name in VARIANTS, f"{name!r} is not a variant"
    trained = name == TRAINED
    systems = {"original": "", TRAINED: project.training_prompt}
    return {
        "name": name,
        "label": label(project, name),
        "trained": trained,
        "system": systems.get(name, project.baseline_prompt),
        "examples": [list(pair) for pair in project.baseline_examples]
        if name in ("examples", "thinking")
        else [],
        "grammar": project.grammar if name in ("grammar", "examples", "thinking") else "",
        "thinking_tokens": project.baseline_thinking_tokens if name == "thinking" else 0,
    }


def judge_file(judge: Judge) -> Path:
    folder = f"models--{judge.repository.replace('/', '--')}"
    return HUB / folder / "snapshots" / judge.revision / judge.file


def require_judge(judge: Judge) -> Path:
    path = judge_file(judge)
    if not path.is_file():
        raise StepFailed(
            f"The judge, {judge.name}, is not on this Mac. Get it with: "
            f"uvx hf download {judge.repository} {judge.file} --revision {judge.revision}"
        )
    return path


def questions(test: Test) -> list[dict]:
    return [{"prompt": row["prompt"], "history": row.get("history", [])} for row in test.rows]


def _named(parts: list, rule: int) -> str:
    """A score made with another rule has another name, so two rules never meet in one table."""
    ruled = parts if rule == FIRST_RULE else [*parts, {"rule": rule}]
    return hashlib.sha256(dumps(ruled).encode()).hexdigest()[:20]


def reader_name(project: Project) -> str:
    return project.judge.name if project.judged else COMPARED


def _reader(project: Project) -> list[str]:
    if not project.judged:
        return [project.meaning]
    return [project.judge.repository, project.judge.revision, project.judge.file]


def _owner(project: Project) -> list[str]:
    """Two use cases can be made from the same traces. Each keeps its own measurements."""
    return [project.id] if project.stays_here else []


def key(project: Project, *, model: str, test: Test, name: str, train_job: str, rule: int) -> str:
    """The same key means the same measurement, so nothing is measured twice and nothing stale is reused.

    With the first rule it also names the saved answers, which no rule changes.
    """
    assert (name == TRAINED) == bool(train_job), "only a trained model comes from a training job"
    used = {k: v for k, v in variant(project, name).items() if k != "label"}
    parts = [
        model,
        catalogue.model(model).revision,
        train_job,
        used,
        project.answer,
        list(test.rows),
        _reader(project),
        *_owner(project),
    ]
    return _named(parts, rule)


def reference_key(project: Project, test: Test, rule: int) -> str:
    return _named([REFERENCE, list(test.rows), _reader(project), *_owner(project)], rule)


def general_key(projects: Path, *, model: str, train_job: str) -> str:
    asked = [list(general_shown(projects)), list(general_rows(projects))]
    parts = [model, catalogue.model(model).revision, train_job, GENERAL_TEST, asked]
    return hashlib.sha256(dumps(parts).encode()).hexdigest()[:20]


def general_rows(projects: Path) -> tuple[dict, ...]:
    return read_lines(projects / GENERAL_FILE)


def general_shown(projects: Path) -> tuple[dict, ...]:
    """Solved questions put before each question. Without them the original wants to reason first, and a
    single letter then measures its form and not its knowledge."""
    return read_lines(projects / GENERAL_SHOWN_FILE)


def find(connection: sqlite3.Connection, measurement: str) -> dict | None:
    row = connection.execute("SELECT * FROM measurements WHERE key = ?", (measurement,)).fetchone()
    if row is None:
        return None
    return {**dict(row), "metrics": json.loads(row["metrics"]), "answers": json.loads(row["answers"])}


def save(
    connection: sqlite3.Connection,
    measurement: str,
    *,
    project: str,
    model: str,
    name: str,
    test: str,
    pipeline_id: str | None,
    loop: int | None,
    judge: str,
    metrics: dict,
    answers: list[dict],
    seconds: float,
    rule: int,
    at: str,
) -> None:
    connection.execute(
        "INSERT OR IGNORE INTO measurements VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            measurement,
            project,
            model,
            name,
            test,
            pipeline_id,
            loop,
            judge,
            dumps(metrics),
            dumps(answers),
            seconds,
            at,
            rule,
        ),
    )


def grade(
    project: Project,
    asked: list[dict],
    given: list[dict],
    meaning: list[float] | None,
    read: list[list[str]] | None = None,
    references: list[str] | None = None,
) -> tuple[dict, list]:
    """The project's own score of each answer, with what a person needs to read it. `read` holds the
    meanings that the judge chose, and `references` the right answers when code compares."""
    assert len(asked) == len(given), f"{len(given)} answers for {len(asked)} questions"
    found = meaning or [None] * len(asked)
    rows = [
        {
            "question": question["prompt"],
            "history": question["history"],
            "answer": answer["answer"],
            "finished": answer["finished"],
            "meaning": share,
        }
        for question, answer, share in zip(asked, given, found, strict=True)
    ]
    right = references or [""] * len(rows)
    graded = project.score(
        [{**row, "reference": reference} for row, reference in zip(rows, right, strict=True)]
    )
    chosen = read or [[]] * len(rows)
    joined = [
        {**row, **verdict, "read": meanings}
        for row, verdict, meanings in zip(rows, graded["verdicts"], chosen, strict=True)
    ]
    return graded["metrics"], joined


def settle(project: Project, references: list[str], measured: dict) -> dict:
    """Where the right answer and the answer are both numbers, they are compared and the judge has no say."""
    given, meaning, read = (measured[name] for name in ("answers", "meaning", "read"))
    if meaning is None:
        return measured
    settled = [
        project.settled(reference, reply["answer"]) if reference else None
        for reference, reply in zip(references, given, strict=True)
    ]
    return {
        **measured,
        "meaning": [
            share if same is None else float(same) for share, same in zip(meaning, settled, strict=True)
        ],
        "read": [found if same is None else [] for found, same in zip(read, settled, strict=True)],
    }


def _graded(project: Project, asked: list[dict], references: list[str], measured: dict) -> tuple[dict, list]:
    if project.judged:
        judged = settle(project, references, measured)
        return grade(project, asked, judged["answers"], judged["meaning"], judged["read"])
    given = measured["answers"]
    same = [
        float(bool(project.settled(reference, reply["answer"])))
        for reference, reply in zip(references, given, strict=True)
    ]
    return grade(project, asked, given, same, None, references)


def grade_test(project: Project, test: Test, measured: dict) -> tuple[dict, list]:
    return _graded(project, questions(test), [row.get("reference", "") for row in test.rows], measured)


def grade_aside(project: Project, rows: list[dict], measured: dict) -> tuple[dict, list]:
    asked = [{"prompt": row["question"], "history": row.get("history", [])} for row in rows]
    metrics, answers = _graded(project, asked, [row["answer"] for row in rows], measured)
    return metrics, [{**answer, "topic": row["topic"]} for answer, row in zip(answers, rows, strict=True)]


def by_category(project: Project, test: Test, answers: list[dict]) -> dict[str, dict]:
    """The only detail of a test that may reach Claude: a score per kind of question, never a question."""
    groups: dict[str, list[float]] = {}
    for row, answer in zip(test.rows, answers, strict=True):
        groups.setdefault(project.categories[row["cat"]], []).append(answer["share"])
    return {
        name: {"questions": len(shares), "score": round(sum(shares) / len(shares), 3)}
        for name, shares in groups.items()
    }


def outcome(answer: dict, right: str) -> tuple[str, str]:
    """right, half or wrong, then the reason in a few words."""
    others = list(dict.fromkeys(meaning for meaning in answer.get("read", []) if meaning != right))
    if answer["share"] == 1:
        return "right", "Right"
    if answer["share"] > 0:
        return "half", f"Unsure, also read as {others[0]}" if others else "The meaning is unclear"
    form = [why for why in answer["why"] if not why.startswith("The meaning")]
    if form:
        return "wrong", form[0].split(":")[0]
    if answer.get("read") == []:
        return "wrong", "Wrong number"
    return "wrong", f"Read as {' or '.join(others)}" if others else "The meaning is wrong"


def with_reference(project: Project, test: Test, answers: list[dict]) -> list[dict]:
    """Adds what the right answer was, for a person to read. It never reaches Claude."""
    extra = ("meaning", "lang", "reference")
    return [
        {
            **answer,
            **dict(zip(("result", "reason"), outcome(answer, row.get("meaning", "")), strict=True)),
            "test_cat": project.categories[row["cat"]],
            **{f"test_{name}": row.get(name, "") for name in extra},
        }
        for row, answer in zip(test.rows, answers, strict=True)
    ]


def interval(passed: float, total: int) -> tuple[float, float]:
    """95% Wilson range of a share. `passed` can hold half points."""
    assert 0 <= passed <= total and total > 0
    rate = passed / total
    centre = rate + Z_95**2 / (2 * total)
    spread = Z_95 * math.sqrt(rate * (1 - rate) / total + Z_95**2 / (4 * total * total))
    scale = 1 + Z_95**2 / total
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


def versus(trained: list[dict], other: list[dict]) -> dict:
    """Question by question on the same test.

    `low` and `high` hold the true gain 95% of the time. A gain is `certain` when this range excludes zero.
    One imagined win and one imagined loss of half a point each widen the range, so that a handful of
    disagreements is not enough. `detectable` only describes the test: the gap it would reveal 8 times in 10.
    """
    total = len(trained)
    assert total > 0, "a test has at least one question"
    better = sum(a["share"] > b["share"] for a, b in zip(trained, other, strict=True))
    worse = sum(a["share"] < b["share"] for a, b in zip(trained, other, strict=True))
    gaps = [a["share"] - b["share"] for a, b in zip(trained, other, strict=True)]
    gain = sum(gaps) / total
    count = total + IMAGINED
    centre = sum(gaps) / count
    variance = (sum(gap * gap for gap in gaps) + IMAGINED / 2) / count - centre**2
    spread = Z_95 * math.sqrt(variance / count)
    low, high = max(-1.0, centre - spread), min(1.0, centre + spread)
    detectable = (Z_95 + Z_80) * math.sqrt(better + worse) / total
    return {
        "better": better,
        "worse": worse,
        "same": total - better - worse,
        "gain": round(gain, 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "detectable": round(detectable, 4),
        "certain": low > 0 or high < 0,
    }


def apart(share: float, other: float, total: int) -> dict:
    """The gap between two shares when only totals are kept. Wider than a comparison question by question."""
    assert total > 0, "a test has at least one question"
    gain = share - other
    spread = Z_95 * math.sqrt((share * (1 - share) + other * (1 - other)) / total)
    return {"gain": round(gain, 4), "certain": abs(gain) > spread}


def verdict(gain: float, *, certain: bool) -> str:
    """The one way to word a gap, for Claude and for the pages."""
    whole = round(abs(gain) * 100)
    points = f"{whole} point{'' if whole == 1 else 's'}"
    if not certain and whole == 0:
        return "The two are level, and any gap could be chance"
    if not certain:
        return f"The gap of {points} could be chance"
    return f"The trained model is {'ahead' if gain > 0 else 'behind'} by {points}, and the gap is real"


def general_gap(general: dict) -> dict:
    return apart(general["trained"], general["original"], general["questions"])


def comparison(connection: sqlite3.Connection, projects: Path, project: Project, scored: list[dict]) -> dict:
    """The last of these trained versions against the original, question by question. `scored` holds what the
    score step of each loop saved."""
    main, last = project.main_metric, scored[-1]
    tests = []
    for test in project.tests:
        found = {name: find(connection, key) for name, key in last["tests"][test.id].items()}
        total, rows = len(test.rows), []
        for name, entry in found.items():
            low, high = interval(entry["metrics"][main] * total, total)
            rows.append(
                {
                    "name": name,
                    "label": label(project, name),
                    "key": entry["key"],
                    "metrics": entry["metrics"],
                    "low": low,
                    "high": high,
                    "seconds": entry["seconds"],
                }
            )
        verdict = against_original(project, found)
        tests.append(
            {
                "id": test.id,
                "name": test.name,
                "note": test.note,
                "questions": total,
                "rows": rows,
                **verdict,
                "categories": {
                    name: by_category(project, test, found[name]["answers"])
                    for name in dict.fromkeys((TRAINED, verdict["best"], verdict["fast"]))
                },
            }
        )
    loops = [
        {
            "loop": loop,
            "score": find(connection, entry["tests"][project.main_test][TRAINED])["metrics"][main],
        }
        for loop, entry in enumerate(scored, start=1)
    ]
    shares = {name: find(connection, key)["metrics"]["general"] for name, key in last["general"].items()}
    total = len(general_rows(projects))
    return {
        "main_metric": main,
        "main_test": project.main_test,
        "rule": project.rule_version,
        "tests": tests,
        "general": {
            "name": GENERAL_NAME,
            "note": GENERAL_NOTE,
            "questions": total,
            "original": shares["original"],
            "trained": shares[TRAINED],
            "ranges": {name: interval(share * total, total) for name, share in shares.items()},
        },
        "loops": loops,
        "best_loop": max(loops, key=lambda entry: entry["score"])["loop"],
    }


def against_original(project: Project, found: dict[str, dict]) -> dict:
    """A trained model against the best that the original can do, and the best it can do as fast."""

    def strongest(names: tuple[str, ...]) -> str:
        rank = {
            name: (found[name]["metrics"][project.main_metric], -found[name]["seconds"]) for name in names
        }
        return max(rank, key=rank.__getitem__)

    trained, best, fast = found[TRAINED]["answers"], strongest(BASELINES), strongest(WITHOUT_THINKING)
    return {
        "best": best,
        "versus": versus(trained, found[best]["answers"]),
        "fast": fast,
        "versus_fast": versus(trained, found[fast]["answers"]),
    }
