"""What is known of each benchmark: how long it takes here, and a version's score against its original."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from statistics import median

from studio import catalogue, measure
from studio import estimate as times
from studio.benchmarks import offered
from studio.benchmarks.offered import BENCHMARKS, Benchmark
from studio.config import Paths
from studio.measure import TRAINED
from studio.projects import Project

ORIGINAL = "original"
ELSEWHERE = "measured_on"
ON_A_COPY = "copy"
LOAD_SECONDS = 6
MEASURED_RUNS = 5
TESTS_DIFFER = 1 / 3
GENERAL_DIFFER = 2 * 0.7 * 0.3
MOSTLY = 0.5
RULES = (
    "Public benchmarks, the same questions for the original and the version, with no instruction. They show "
    "what the training cost or gave outside its use case. `verdict` decides whether a gap is real. "
    "`answers_in_the_learnt_form` counts the version's answers that had the form of its use case instead of "
    "words: when `the_form_explains_a_fall` is true, a fall shows the new form. Otherwise it is real damage, "
    "and must be said. They never choose settings or examples."
)


def name_of(benchmark: Benchmark) -> str:
    return f"{measure.BENCHMARK_PREFIX}{benchmark.id}"


def keys(paths: Paths, version: dict, benchmark: Benchmark) -> dict[str, str]:
    jobs = {ORIGINAL: "", TRAINED: version["train_job"]}
    return {
        subject: offered.key(paths.projects, benchmark, model=version["model"], train_job=job)
        for subject, job in jobs.items()
    }


def _seconds(
    connection: sqlite3.Connection, benchmark: Benchmark, model: str, subject: str, count: int
) -> tuple[float, bool]:
    """As measured here on this model, or a first guess from its size. And which of the two it is."""
    rows = connection.execute(
        """SELECT seconds FROM measurements WHERE test = ? AND model = ? AND variant = ?
           ORDER BY created_at DESC LIMIT ?""",
        (name_of(benchmark), model, subject, MEASURED_RUNS),
    ).fetchall()
    if rows:
        return median(row["seconds"] for row in rows), True
    return benchmark.question_seconds * count * catalogue.model(model).relative_speed, False


def estimate(connection: sqlite3.Connection, paths: Paths, model: str) -> dict[str, dict]:
    """The time of each benchmark for a new version of this model. The original only counts the first time."""
    found = {}
    for benchmark in BENCHMARKS:
        count = len(offered.rows(paths.projects, benchmark))
        original = offered.key(paths.projects, benchmark, model=model, train_job="")
        known = measure.find(connection, original) is not None
        own, first = (_seconds(connection, benchmark, model, one, count) for one in (TRAINED, ORIGINAL))
        found[benchmark.id] = {
            "seconds": math.ceil(own[0]),
            "measured": own[1],
            "original_seconds": 0 if known else math.ceil(first[0]),
        }
    return found


def run_seconds(connection: sqlite3.Connection, paths: Paths, model: str, wanted: list[str]) -> int:
    """What the chosen benchmarks add to a run."""
    if not wanted:
        return 0
    times = estimate(connection, paths, model)
    chosen = [times[benchmark.id] for benchmark in offered.chosen(wanted)]
    return 2 * LOAD_SECONDS + sum(time["seconds"] + time["original_seconds"] for time in chosen)


def smallest_gap(questions: int, *, differing: float) -> float:
    """What a check of this size sees four times out of five, when two models differ on this share of it."""
    return round((measure.Z_95 + measure.Z_80) * math.sqrt(differing / questions), 3)


def always(projects: Path, project: Project) -> list[dict]:
    """The checks of every run: the tests of the use case, then the general questions."""
    each = times.ruled_seconds(project) if project.ruled else times.JUDGE_SECONDS if project.judged else 0
    tests = sorted(project.tests, key=lambda test: test.id != project.main_test)
    found = [
        {
            "id": test.id,
            "name": test.name,
            "measures": test.note,
            "questions": len(test.rows),
            "smallest_gap": smallest_gap(len(test.rows), differing=TESTS_DIFFER),
            "seconds": math.ceil(len(test.rows) * (times.ANSWER_SECONDS[TRAINED] + each)),
            "decides": test.id == project.main_test,
            "general": False,
        }
        for test in tests
    ]
    general = {
        "id": measure.GENERAL_TEST,
        "name": measure.GENERAL_NAME,
        "measures": "School science, four choices. Shows if it scores lower after training.",
        "questions": len(measure.general_rows(projects)),
        "smallest_gap": smallest_gap(len(measure.general_rows(projects)), differing=GENERAL_DIFFER),
        "seconds": times.GENERAL_SECONDS,
        "decides": False,
        "general": True,
    }
    return [*found, general]


def _side(answers: list[dict]) -> dict:
    passed, total = sum(answer["share"] for answer in answers), len(answers)
    low, high = measure.interval(passed, total)
    return {"score": passed / total, "low": low, "high": high}


def result(
    connection: sqlite3.Connection, paths: Paths, project: Project, version: dict, benchmark: Benchmark
) -> dict | None:
    """The version against its original, question by question, without those the training examples hold."""
    found = {
        subject: measure.find(connection, key) for subject, key in keys(paths, version, benchmark).items()
    }
    if None in found.values():
        return None
    skipped = set(found[TRAINED]["metrics"]["studied"])
    before, after = (
        [answer for at, answer in enumerate(found[subject]["answers"]) if at not in skipped]
        for subject in (ORIGINAL, TRAINED)
    )
    if not after:
        return None
    checks = measure.general_checks(connection, version["pipeline_id"], version["loop"])
    versus = measure.versus(after, before, checks=checks)
    return {
        "questions": len(after),
        "studied": len(skipped),
        "before": _side(before),
        "after": _side(after),
        "in_form": sum(project.has_the_form(answer["answer"]) for answer in after) if benchmark.words else 0,
        "versus": versus,
        "verdict": measure.verdict(versus["gain"], certain=versus["certain"]),
        "seconds": found[TRAINED]["seconds"],
        "measured_at": found[TRAINED]["created_at"],
        "on_a_copy": any(one["metrics"].get(ELSEWHERE) == ON_A_COPY for one in found.values()),
    }


def in_one_line(names: list[str]) -> str:
    """ "Arithmetic", "Reading in French" become "arithmetic and reading in French"."""
    said = [name[:1].lower() + name[1:] for name in names]
    return " and ".join(filter(None, (", ".join(said[:-1]), said[-1])))


def _taken(connection: sqlite3.Connection, version: dict) -> list[Benchmark]:
    rows = connection.execute(
        "SELECT DISTINCT test FROM measurements WHERE pipeline_id = ? AND loop = ?",
        (version["pipeline_id"], version["loop"]),
    ).fetchall()
    tests = {row["test"] for row in rows}
    return [benchmark for benchmark in BENCHMARKS if name_of(benchmark) in tests]


def outside(connection: sqlite3.Connection, paths: Paths, project: Project, version: dict) -> list[dict]:
    """Each benchmark outside the use case that a version took, against its original model."""
    found = []
    general = [
        measure.find(connection, measure.general_key(paths.projects, model=version["model"], train_job=job))
        for job in ("", version["train_job"])
    ]
    if all(general):
        before, after = (entry["metrics"]["general"] for entry in general)
        count = len(measure.general_rows(paths.projects))
        checks = measure.general_checks(connection, version["pipeline_id"], version["loop"])
        gap = measure.apart(after, before, count, checks=checks)
        guessing = measure.interval(after * count, count)[0] <= measure.GENERAL_GUESSING
        found.append(
            {
                **{"id": measure.GENERAL_TEST, "name": measure.GENERAL_NAME},
                **{"before": before, "after": after, "gap": gap, "guessing": guessing},
            }
        )
    for benchmark in _taken(connection, version):
        told = result(connection, paths, project, version, benchmark)
        if told is not None:
            before, after = told["before"]["score"], told["after"]["score"]
            guessing = told["after"]["low"] <= benchmark.guessing and not benchmark.words
            found.append(
                {
                    **{"id": benchmark.id, "name": benchmark.name},
                    **{"before": before, "after": after, "gap": told["versus"], "guessing": guessing},
                }
            )
    return found


def lost(taken: list[dict]) -> dict | None:
    """What a version surely lost outside its use case. The pages, the runs and Saphira all tell this one
    result, so none of them can announce a gain and forget what it cost."""
    fell = [one for one in taken if one["gap"]["certain"] and one["gap"]["gain"] < 0]
    if not fell:
        return None
    whole = measure.whole
    return {
        "ids": [one["id"] for one in fell],
        "said": f"lost points on {in_one_line([one['name'] for one in fell])}",
        "fell": " ".join(
            f"{one['name']} fell from {whole(one['before'])}% to {whole(one['after'])}%"
            f"{', close to guessing' if one['guessing'] else ''}."
            for one in fell
        ),
    }


def form_explains(told: dict) -> bool:
    """Whether most answers had the learnt form, so that a fall shows it and not damage."""
    return told["in_form"] >= MOSTLY * told["questions"]


def for_claude(connection: sqlite3.Connection, paths: Paths, project: Project, version: dict) -> dict | None:
    """The scores only. The questions are public, but the answers of a private version stay here."""
    found = []
    for benchmark in BENCHMARKS:
        told = result(connection, paths, project, version, benchmark)
        if told is not None:
            found.append(
                {
                    "benchmark": f"{benchmark.name} ({benchmark.source})",
                    "measures": benchmark.measures,
                    "needs_a_written_answer": benchmark.words,
                    "questions": told["questions"],
                    "answers_in_the_learnt_form": told["in_form"],
                    "the_form_explains_a_fall": form_explains(told),
                    "original": round(100 * told["before"]["score"], 1),
                    "version": round(100 * told["after"]["score"], 1),
                    "range_in_points": [round(100 * told["versus"][side], 1) for side in ("low", "high")],
                    "gap_is_real": told["versus"]["certain"],
                    "verdict": told["verdict"],
                }
            )
    return {"how_to_read_it": RULES, "scores": found} if found else None
