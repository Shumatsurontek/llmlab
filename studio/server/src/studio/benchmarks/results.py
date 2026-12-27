"""What is known of each benchmark: how long it takes here, and a version's score against its original."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from statistics import median

from studio import catalogue, measure
from studio import estimate as times
from studio.benchmarks import offered
from studio.benchmarks.offered import BENCHMARKS, EVERY, GENERAL, Benchmark
from studio.config import Paths
from studio.measure import TRAINED
from studio.projects import Project, Test

ORIGINAL = "original"
ELSEWHERE = "measured_on"
ON_A_COPY = "copy"
LOAD_SECONDS = 6
NOT_PLAYED = "hasn't played whole games"
MEASURED_RUNS = 5
TESTS_DIFFER = 1 / 3
WRITTEN_DIFFER = 2 * 0.7 * 0.3
FOUR_WAYS_DIFFER = 0.052
MOSTLY = 0.5
RULES = (
    "Public benchmarks, the same questions for the original and the version, with the same instructions if "
    "any. They show what the training cost or gave outside its use case. `verdict` decides whether a gap is "
    "real. "
    "`answers_in_the_learnt_form` counts the version's answers that had the form of its use case instead of "
    "words: when `the_form_explains_a_fall` is true, a fall shows the new form. Otherwise the version really "
    "scores lower there, and it must be said. When a gap could be chance, a smaller one than "
    "`a_gap_under_this_many_points_can_go_unseen` may exist: never say that nothing was lost. Say that a "
    "version scores lower, never that it forgot. They never choose settings or examples."
)
NO_FIGURES = (
    "Each question was asked once, the old way. No figure is given, because it can't be compared with a "
    "version whose questions were asked four times. The person can measure it again from the scores of this "
    "version, free, on this Mac."
)


def name_of(benchmark: Benchmark) -> str:
    return benchmark.id if benchmark is GENERAL else f"{measure.BENCHMARK_PREFIX}{benchmark.id}"


def keys(paths: Paths, version: dict, benchmark: Benchmark, *, asked_by: int | None = None) -> dict[str, str]:
    jobs = {ORIGINAL: "", TRAINED: version["train_job"]}
    return {
        subject: offered.key(
            paths.projects, benchmark, model=version["model"], train_job=job, asked_by=asked_by
        )
        for subject, job in jobs.items()
    }


def pair(
    connection: sqlite3.Connection, paths: Paths, version: dict, benchmark: Benchmark
) -> tuple[dict[str, dict], bool] | None:
    """A version and its original, both asked the same way, and whether it is the old one. Never a mix."""
    today = offered.rule(benchmark)
    for by in dict.fromkeys((today, offered.ONCE)):
        named = keys(paths, version, benchmark, asked_by=by)
        found = {subject: measure.find(connection, key) for subject, key in named.items()}
        if None not in found.values():
            return found, by != today
    return None


def _seconds(
    connection: sqlite3.Connection, benchmark: Benchmark, model: str, subject: str, count: int
) -> tuple[float, bool]:
    """As measured here on this model, or a first guess from its size. And which of the two it is."""
    rows = connection.execute(
        """SELECT seconds FROM measurements WHERE test = ? AND model = ? AND variant = ? AND rule = ?
           AND seconds > 0 ORDER BY created_at DESC LIMIT ?""",
        (name_of(benchmark), model, subject, offered.rule(benchmark), MEASURED_RUNS),
    ).fetchall()
    if rows:
        return median(row["seconds"] for row in rows), True
    asked = count * offered.places(benchmark)
    return benchmark.question_seconds * asked * catalogue.model(model).answering_time, False


def estimate(connection: sqlite3.Connection, paths: Paths, model: str) -> dict[str, dict]:
    """The time of each benchmark for a new version of this model. The original only counts the first time."""
    found = {}
    for benchmark in EVERY:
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


def least_to_show(score: float, questions: int) -> float | None:
    """The score that a version has to reach before a test of this size shows its gain four times out of five,
    when both are wrong on questions that have nothing in common. None when even a perfect one would not."""
    for reached in range(math.floor(100 * score) + 1, 101):
        version = reached / 100
        differing = score * (1 - version) + version * (1 - score)
        if version - score >= smallest_gap(questions, differing=differing):
            return version
    return None


def untrained(connection: sqlite3.Connection, paths: Paths, dataset: str) -> list[dict]:
    """What the original models already get on a benchmark made from this dataset, as measured on this Mac."""
    found = []
    for benchmark in EVERY:
        if benchmark.link != f"{offered.HUB}{dataset}":
            continue
        questions = len(offered.rows(paths.projects, benchmark))
        for model in catalogue.MODELS:
            key = offered.key(paths.projects, benchmark, model=model.id, train_job="")
            if held := measure.find(connection, key):
                side = _side(measure.general_share(held) * questions, questions)
                found.append({"benchmark": benchmark.name, "model": model.name, **side})
    return sorted(found, key=lambda one: -one["score"])


def before_a_run(benchmark: Benchmark, questions: int) -> float:
    """The smallest gap to expect. Asked four times, two models differ less by luck: `FOUR_WAYS_DIFFER` is the
    largest mean squared gap that four comparisons gave on 27 December 2026."""
    differing = FOUR_WAYS_DIFFER if offered.places(benchmark) > 1 else WRITTEN_DIFFER
    return smallest_gap(questions, differing=differing)


def always(projects: Path, project: Project) -> list[dict]:
    """The checks of every run: the tests of the use case, then the general questions."""
    game = offered.game_of(project.suggested_benchmarks)
    each = times.answer_seconds(project, TRAINED, catalogue.DEFAULT_MODEL) + times.read_seconds(project)
    tests = sorted(project.tests, key=lambda test: test.id != project.main_test)
    found = [
        {
            "id": test.id,
            "name": test.name,
            "measures": test.note,
            "questions": len(test.rows),
            "smallest_gap": smallest_gap(len(test.rows), differing=TESTS_DIFFER),
            "seconds": math.ceil(len(test.rows) * each),
            "decides": test.id == project.main_test and game is None,
            "general": False,
        }
        for test in tests
    ]
    questions = len(measure.general_rows(projects))
    general = {
        "id": GENERAL.id,
        "name": GENERAL.name,
        "measures": GENERAL.measures,
        "questions": questions,
        "smallest_gap": before_a_run(GENERAL, questions),
        "seconds": math.ceil(questions * offered.places(GENERAL) * GENERAL.question_seconds),
        "decides": False,
        "general": True,
    }
    return [*found, general]


def _side(passed: float, total: int) -> dict:
    low, high = measure.interval(passed, total)
    return {"score": passed / total, "low": low, "high": high}


def result(
    connection: sqlite3.Connection, paths: Paths, project: Project, version: dict, benchmark: Benchmark
) -> dict | None:
    """The version against its original, question by question, without those the training examples hold."""
    held = pair(connection, paths, version, benchmark)
    if held is None:
        return None
    found, once = held
    checks = measure.general_checks(connection, version["pipeline_id"], version["loop"])
    skipped = set(found[TRAINED]["metrics"].get("studied", []))
    before, after = (
        [answer for at, answer in enumerate(found[subject]["answers"]) if at not in skipped]
        for subject in (ORIGINAL, TRAINED)
    )
    if found[TRAINED]["answers"]:
        if not after:
            return None
        total = len(after)
        passed = [sum(answer["share"] for answer in side) for side in (before, after)]
        versus = measure.versus(after, before, checks=checks)
    else:
        total = len(offered.rows(paths.projects, benchmark))
        shares = [measure.general_share(found[subject]) for subject in (ORIGINAL, TRAINED)]
        passed = [share * total for share in shares]
        versus = measure.apart(shares[1], shares[0], total, checks=checks)
    return {
        "once": once,
        "questions": total,
        "studied": len(skipped),
        "before": _side(passed[0], total),
        "after": _side(passed[1], total),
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
    """Each benchmark outside the use case that a version took, against its original model. `once` marks those
    asked the old way: their figures never stand beside those of another version."""
    found = []
    for benchmark in (GENERAL, *_taken(connection, version)):
        told = result(connection, paths, project, version, benchmark)
        if told is not None:
            before, after = told["before"]["score"], told["after"]["score"]
            guessing = told["after"]["low"] <= benchmark.guessing and not benchmark.words
            found.append(
                {
                    **{"id": benchmark.id, "name": benchmark.name, "once": told["once"]},
                    "questions": told["questions"],
                    **{"before": before, "after": after, "gap": told["versus"], "guessing": guessing},
                    **{"ranges": [[told[side]["low"], told[side]["high"]] for side in ("before", "after")]},
                }
            )
    return found


def lost(taken: list[dict]) -> dict | None:
    """What a version surely lost outside its use case. The pages, the runs and Saphira all tell this one
    result, so none of them can announce a gain and forget what it cost."""
    fell = [one for one in taken if one["gap"]["certain"] and one["gap"]["gain"] < 0]
    if not fell:
        return None
    today = [one for one in fell if not one["once"]]
    named = in_one_line([one["name"] for one in today or fell])
    return {
        "ids": [one["id"] for one in fell],
        "said": f"lost points on {named}{'' if today else ', measured the old way'}",
        "fell": " ".join(_fell(one) for one in fell),
    }


def _fell(one: dict) -> str:
    """These sentences stand beside those of other versions, so the old way gives no figure."""
    near = ", close to guessing" if one["guessing"] else ""
    if one["once"]:
        return f"{one['name']} scored lower{near}, measured the old way: each question was asked once."
    return f"{one['name']} fell from {measure.whole(one['before'])}% to {measure.whole(one['after'])}%{near}."


def less_right(project: Project, test: Test, name: str, mine: dict, original: dict | None) -> str:
    """Said when a version finds the right content less often than its original, form set aside, and only when
    the comparison question by question shows it. It counts what the column of the page counts, or stays
    silent."""
    if original is None or project.form.content is None:
        return ""
    before, after = (measured["metrics"]["right_content"] for measured in (original, mine))
    if after >= before:
        return ""
    held, formed = [], []
    for measured in (mine, original):
        rows = [
            {**answer, "reference": row["reference"]}
            for answer, row in zip(measured["answers"], test.rows, strict=True)
        ]
        held.append([{"share": float(project.form.content(row))} for row in rows])
        kept = [row["finished"] and not project.problems(row["question"], row["answer"]) for row in rows]
        formed.append([{"share": float(one)} for one in kept])
    counted = [sum(one["share"] for one in side) / len(side) for side in held]
    if any(not math.isclose(own, shown) for own, shown in zip(counted, (after, before), strict=True)):
        return ""
    if not measure.versus(*held)["certain"]:
        return ""
    form = measure.versus(*formed)
    learnt = form["certain"] and form["gain"] > 0
    thing = project.metric_labels["right_content"]
    finds = f"finds the {thing[:1].lower()}{thing[1:]} less often than the original"
    figures = f"{measure.whole(after)}% against {measure.whole(before)}%"
    if learnt:
        return f"{name} learnt the format, but {finds}: {figures}."
    return f"{name} {finds}, however it is written: {figures}."


def games_said(name: str, *, won: int, before: int, games: int, certain: bool) -> str:
    """The one sentence about whole games, the same on every page."""
    if not certain:
        return f"{name} and the original are too close to tell on whole games"
    return f"{name} wins {won} of {games} games, and the original won {before}"


def whole_games(project: Project, number: int, taken: list[dict]) -> dict | None:
    """What a version won in the games that compare its use case, against its original."""
    game = offered.game_of(project.suggested_benchmarks)
    if game is None:
        return None
    name, one = f"Version {number}", next((one for one in taken if one["id"] == game.id), None)
    if one is None:
        return {"played": False, "said": f"{name} {NOT_PLAYED}"}
    games, (_, (low, high)) = one["questions"], one["ranges"]
    before, won = (round(one[side] * games) for side in ("before", "after"))
    certain = one["gap"]["certain"]
    said = games_said(name, won=won, before=before, games=games, certain=certain)
    return {
        **{"played": True, "won": won, "original": before, "of": games, "certain": certain, "said": said},
        **{"score": one["after"], "low": low, "high": high},
    }


def form_explains(told: dict) -> bool:
    """Whether most answers had the learnt form, so that a fall shows it and not damage."""
    return told["in_form"] >= MOSTLY * told["questions"]


def for_claude(connection: sqlite3.Connection, paths: Paths, project: Project, version: dict) -> dict | None:
    """The scores only. The questions are public, but the answers of a private version stay here."""
    found = []
    for benchmark in BENCHMARKS:
        told = result(connection, paths, project, version, benchmark)
        if told is not None and told["once"]:
            found.append(
                {
                    "benchmark": f"{benchmark.name} ({benchmark.source})",
                    "gap_is_real": told["versus"]["certain"],
                    "measured_the_old_way": NO_FIGURES,
                }
            )
        elif told is not None:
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
                    "a_gap_under_this_many_points_can_go_unseen": round(
                        100 * told["versus"]["detectable"], 1
                    ),
                    "verdict": told["verdict"],
                }
            )
    return {"how_to_read_it": RULES, "scores": found} if found else None
