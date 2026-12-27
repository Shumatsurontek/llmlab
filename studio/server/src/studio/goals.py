"""Where a model can gain points: the use cases that come with training data and a public test.

A score here is measured, or absent. Before a training it comes from the messages kept aside, because it helps
to choose, and the test stays closed. What close models reached is always shown with its source."""

from __future__ import annotations

import sqlite3

from studio import best_prompt, catalogue, estimate, examples, library, measure, other_prompts, prompt_check
from studio.benchmarks.results import smallest_gap
from studio.config import Paths
from studio.errors import Refused
from studio.projects import Project, list_projects
from studio.settings import STARTING_SETTINGS
from studio.trainer import Trainer
from studio.writer import writer_of

HOPE = (0.20, 0.75)
NEAR = 0.03
TOLD = ("says", "test", "low", "high", "who", "link", "published_questions", "epochs", "more")
NO_GOAL = "This use case isn't one of the goals"


def _percent(share: float) -> int:
    return measure.whole(share)


def warning(score: float, reached: float) -> str:
    """Why little may move, or nothing. It never takes the choice away from the person."""
    if score >= reached - NEAR:
        return "Already near what close models reached: little may move."
    if score < HOPE[0]:
        return f"Under {_percent(HOPE[0])}%: probably too hard for this model, so little may move."
    return f"Over {_percent(HOPE[1])}%: little is left to gain." if score > HOPE[1] else ""


def _has_examples(connection: sqlite3.Connection, project: Project) -> bool:
    return (
        connection.execute("SELECT 1 FROM examples WHERE project = ? LIMIT 1", (project.id,)).fetchone()
        is not None
    )


def _start(connection, paths: Paths, trainer: Trainer, project: Project, model: str, *, here: bool) -> dict:
    """The score of the untrained model with its best prompt, or what a measure would take."""
    told = prompt_check.view(connection, paths, trainer, project, model)
    if not here:
        aside = sum(examples.is_validation(row["question"], row["conversation"]) for row in _own(project))
        told["messages"] = min(aside, best_prompt.MOST_MESSAGES)
        told["estimate"] = prompt_check._seconds(connection, paths, trainer, project, model, told["messages"])
        told["cannot"] = ""
    result, now = told.pop("result"), None
    if result:
        best = next(line for line in result["lines"] if line["name"] == result["best"])
        now = {name: best[name] for name in ("score", "low", "high", "label")}
        now["messages"] = result["messages"]
    return {**told, "now": now}


def _own(project: Project) -> list[dict]:
    return [{"conversation": "", "history": [], **row} for row in project.starters]


def _trained(connection: sqlite3.Connection, paths: Paths, project: Project, model: str) -> dict | None:
    """The latest version of this model against its best prompt, both on the whole test."""
    if not library.models(connection, paths, project):
        return None
    lines, test = library.benchmark(connection, paths, project)["lines"], project.main_test
    versions = [
        line
        for line in lines
        if line["model"] == model and (test in line["verdicts"] or test in line["so_far"])
    ]
    if not versions:
        return None
    line = max(versions, key=lambda line: line["version"])
    own = line["tests"][test]["metrics"][project.main_metric]
    if test in line["so_far"]:
        return {"version": line["version"], "before": None, "after": own, "so_far": line["so_far"][test]}
    verdict = line["verdicts"][test]
    prompt = next(one for one in lines if one["model"] == model and one["kind"] == verdict["best"])
    before = prompt["tests"][test]["metrics"][project.main_metric]
    gap = {name: verdict["versus"][name] for name in ("gain", "low", "high", "certain")}
    gap["chosen_on"] = verdict["chosen_on"]
    return {"version": line["version"], "before": before, "after": own, "so_far": "", **gap}


def _times(
    connection, earlier: estimate.Past, project: Project, model: str, *, writer: str, messages: int
) -> dict:
    """One training here with the settings of the goal, then the scores that follow it."""
    learned = examples.to_learn(connection, project.id, writer=writer) or [
        row for row in _own(project) if not examples.is_validation(row["question"], row["conversation"])
    ]
    settings = STARTING_SETTINGS.model_copy(update={"epochs": project.aim["epochs"]})
    system = project.training_prompt
    ideas = estimate.typical(
        earlier,
        model=model,
        examples=len(learned),
        settings=settings,
        system=system,
        like=learned,
        most_tokens=project.most_tokens,
    )
    idea = next(one for one in ideas if one["gpu"] == "mac" and one["method"] == settings.method)
    asked = sum(len(test.rows) for test in project.tests)
    paces = best_prompt.paces(connection, project, model)
    first, later = (
        estimate.score_span(project, model, dict.fromkeys(wanted, asked), judged=0, paces=paces)
        for wanted in (measure.SCORED_IN_A_RUN, (measure.TRAINED,))
    )
    return {
        "seconds": idea["expected_seconds"],
        "fits": idea["fits"],
        "examples": len(learned),
        "first_scores": first.rounded(),
        "later_scores": later.rounded(),
        "other_prompts": other_prompts.span_after_a_run(connection, project, model, messages).rounded(),
    }


def _goal(connection, paths: Paths, trainer: Trainer, earlier, project: Project, model: str) -> dict:
    aim, writer = project.aim, writer_of(trainer.name)
    test = next(test for test in project.tests if test.id == project.main_test)
    here = _has_examples(connection, project)
    start = _start(connection, paths, trainer, project, model, here=here)
    trained = _trained(connection, paths, project, model)
    least = smallest_gap(len(test.rows), differing=aim["differs"])
    return {
        "id": project.id,
        "name": project.name,
        **{name: aim[name] for name in TOLD},
        "questions": len(test.rows),
        "start": start,
        "trained": trained,
        "warning": warning(start["now"]["score"], aim["low"]) if start["now"] and not trained else "",
        "smallest_gain": [least, max(least, aim.get("gain_most", 0))],
        "training": _times(connection, earlier, project, model, writer=writer, messages=start["messages"]),
    }


def _said(name: str, goals: list[dict]) -> dict:
    """One sentence with the most useful fact, then its figures."""
    done = next((goal for goal in goals if goal["trained"]), None)
    if done:
        told = done["trained"]
        if told["so_far"]:
            return {
                "title": f"{done['name']}: {measure.lower(told['so_far'])}",
                "line": f"Version {told['version']} is trained. What it gained is known once "
                "the best prompt is scored too.",
            }
        size = measure.in_points(told["gain"])
        points = f"{size} point{'' if size == '1' else 's'}"
        result = (
            "too close to tell"
            if not told["certain"]
            else f"{points} {'gained' if told['gain'] > 0 else 'lost'}"
        )
        return {
            "title": f"{done['name']}: {result}",
            "line": f"Version {told['version']} gets {_percent(told['after'])}% on the test, and the best "
            f"prompt gets {_percent(told['before'])}%. The rest is in its own use case.",
        }
    known = [goal for goal in goals if goal["start"]["now"]]
    room = next((goal for goal in known if not goal["warning"]), None)
    if room:
        return {
            "title": f"{room['name']}: room to gain for {name}",
            "line": f"It starts at {_percent(room['start']['now']['score'])}%, where close models reached "
            f"{_percent(room['low'])} to {_percent(room['high'])}% after training.",
        }
    if known and len(known) == len(goals):
        return {
            "title": f"Little may move for {name}",
            "line": "Each line says why. You can still train for it, or try another model.",
        }
    return {
        "title": f"Where can {name} gain points?",
        "line": "Measure first: a training gains most when the start is between "
        f"{_percent(HOPE[0])} and {_percent(HOPE[1])}%.",
    }


def view(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, model: str) -> dict:
    known, earlier = catalogue.model(model), estimate.past(connection)
    goals = [
        _goal(connection, paths, trainer, earlier, project, model)
        for project in list_projects(paths.projects)
        if project.aim
    ]
    return {
        "model": known.id,
        "name": known.name,
        **_said(known.name, goals),
        "simulated": trainer.name == "fake",
        "goals": goals,
    }


def bring_examples(connection: sqlite3.Connection, trainer: Trainer, project: Project) -> int:
    """The training data that comes with a goal, once. The person still approves it before a training."""
    if not project.aim:
        raise Refused(NO_GOAL)
    if _has_examples(connection, project):
        return 0
    return examples.add_starters(connection, project, writer=writer_of(trainer.name))["added"]


def measure_start(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, model: str
) -> None:
    if refusal := prompt_check._not_now(trainer, project, catalogue.model(model).id):
        raise Refused(refusal)
    bring_examples(connection, trainer, project)
    prompt_check.ask(connection, paths, trainer, project, model)
