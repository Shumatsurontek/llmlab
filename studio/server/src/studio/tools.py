"""What Saphira can look at: a closed list of tools that read the studio. None can change it."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from studio import (
    activations,
    best_prompt,
    catalogue,
    engine,
    estimate,
    examples,
    inside,
    ledger,
    library,
    measure,
    other_prompts,
    prompt_check,
)
from studio.benchmarks import results
from studio.config import Paths
from studio.examples import STAND_IN
from studio.judging.rules import checked
from studio.limits import gpu_budget_usd
from studio.pilot import Gap
from studio.pipeline.figures import by_kind, by_topic, curve, percent
from studio.projects import Project, Test
from studio.settings import STARTING_SETTINGS, TunableSettings
from studio.traces import drops, share, usecase

FAILED_READ = 12
MOST_POINTS = 24
MOST_VERSIONS = 12
MOST_REFUSAL_CHARS = 160
IMPORTS_READ = 3
INSIDE_RULES = (
    "Every version here was trained as a whole, then some blocks were put back to the original. This can't "
    "say which blocks to train, where a skill is, or what one block learned, and you never advise to train "
    "fewer blocks. A right answer however it is written and one written as agreed are two scores: keep them "
    "apart, and give each with its range. What is not in `surely_changed` could be chance: say there is no "
    "sign of it, not that there is no effect. A mix can do worse than both models. These messages are not "
    "the test."
)
STAYS_HERE = "Their text comes from the person's traces. It stays on this Mac, and you can't read it."


class Read(BaseModel):
    """One thing to look at. The numbers that a tool doesn't use are ignored."""

    model_config = ConfigDict(extra="forbid")

    tool: Literal[
        "version", "compare", "examples", "runs", "models", "test", "imports", "inside", "activations"
    ]
    version: Annotated[int, Field(ge=0, le=999)]
    other: Annotated[int, Field(ge=0, le=999)]


@dataclass(frozen=True, kw_only=True)
class Desk:
    """What one question may read: this project, and nothing else."""

    connection: sqlite3.Connection
    paths: Paths
    project: Project
    writer: str
    open_message: str = ""
    gaps: list[Gap] = field(default_factory=list)
    _lines: list[dict] = field(default_factory=list)

    def lines(self) -> list[dict]:
        if not self._lines:
            self._lines.extend(library.benchmark(self.connection, self.paths, self.project)["lines"])
        return self._lines

    def trained(self) -> dict[int, dict]:
        return {line["version"]: line for line in self.lines() if line["kind"] == measure.TRAINED}


@dataclass(frozen=True, kw_only=True)
class Looked:
    title: str
    found: dict
    seconds: float


def tuned(settings: dict) -> dict:
    return {name: settings[name] for name in TunableSettings.model_fields}


def _failed(answers: list[dict]) -> list[dict]:
    wrong = [row for row in answers if not row["passed"]]
    return [{name: row[name] for name in ("question", "answer", "why")} for row in wrong[:FAILED_READ]]


def _gap(desk: Desk, versus: dict, *, named: tuple[str, ...], against: str) -> dict:
    said = measure.verdict(versus["gain"], certain=versus["certain"])
    desk.gaps.append(Gap(named=named, certain=versus["certain"], fact=f"{against}: {said}."))
    found = {"gap_in_points": percent(versus["gain"]), "gap_is_real": versus["certain"], "verdict": said}
    if "low" in versus:
        found["range_in_points"] = [percent(versus["low"]), percent(versus["high"])]
    return found


def _pace(desk: Desk, test: Test, measured: dict) -> dict[str, float | str | bool]:
    """Every time is set beside that of the latest version, whichever version is looked at."""
    scored = [
        line["tests"][test.id] for _, line in sorted(desk.trained().items()) if test.id in line["tests"]
    ]
    latest = scored[-1] if scored else measured
    if not measure.same_clock(measured, latest):
        return {"seconds_per_answer": measure.TIMED_APART}
    pace = {"seconds_per_answer": round(measured["seconds"] / len(test.rows), 2)}
    return {**pace, "time_is_partly_estimated": True} if measured["about"] else pace


FEW_GAMES = "This many games only show large gaps. When a gap could be chance, neither one is better."


def _decides(project: Project, test: str) -> bool:
    """The test of the next call never decides between players of a game: whole games do."""
    return test == project.main_test and library.game_of(project) is None


def _on_games(line: dict) -> dict:
    """What a version won in whole games. Nothing for a use case that isn't made from games."""
    told = line["games"]
    if told is None:
        return {}
    if not told["played"]:
        return {"whole_games_that_decide": told["said"]}
    return {
        "whole_games_that_decide": {
            "won": told["won"],
            "won_by_the_original": told["original"],
            "games": told["of"],
            "verdict": told["said"],
        }
    }


def _on_tests(desk: Desk, line: dict) -> list[dict]:
    """Where a version stands, as a whole. Scores by type would let a frozen test choose the next examples."""
    project, found = desk.project, []
    for test in project.tests:
        measured = line["tests"].get(test.id)
        if measured is None:
            continue
        verdict = line["verdicts"].get(test.id)
        found.append(
            {
                "test": test.name,
                "decides_which_version_is_better": _decides(project, test.id),
                "messages": len(test.rows),
                "score": percent(measured["metrics"][project.main_metric]),
                "wrong": measured["wrong"],
                **measure.for_claude(measured),
                **_pace(desk, test, measured),
                **({"compared_so_far": line["so_far"][test.id]} if test.id in line["so_far"] else {}),
                **(
                    {}
                    if verdict is None
                    else {
                        "against_the_best_prompt_on_the_same_model": _gap(
                            desk,
                            verdict["versus"],
                            named=(line["label"].lower(),),
                            against=f"{line['label']} and the best prompt on the same model, "
                            f"{measure.lower(test.name)}",
                        )
                    }
                ),
            }
        )
    return found


def _who_scores(project: Project) -> str:
    if project.ruled:
        rules = "one yes-or-no rule" if len(project.rules) == 1 else f"{len(project.rules)} yes-or-no rules"
        return f"a second model on this Mac, with {rules} of the person. {checked(project.check)}"
    return "a second model on this Mac" if project.judged else "code, with no model"


def overview(desk: Desk) -> dict:
    """What every question starts with: enough to choose what to look at, or to answer at once."""
    project, trained = desk.project, desk.trained()
    main = next(test for test in project.tests if test.id == project.main_test)
    numbers, game = sorted(trained, reverse=True), library.game_of(project)

    def score(line: dict) -> int | None:
        measured = line["tests"].get(main.id)
        return None if measured is None else percent(measured["metrics"][project.main_metric])

    def limit(line: dict) -> dict:
        measured = line["tests"].get(main.id)
        return {} if measured is None else measure.for_claude(measured)

    def pace(line: dict) -> dict[str, float | str | bool | None]:
        measured = line["tests"].get(main.id)
        return {"seconds_per_answer": None} if measured is None else _pace(desk, main, measured)

    prompts: dict[str, dict] = {}
    for number in sorted(trained):
        verdict, model = trained[number]["verdicts"].get(main.id), trained[number]["model"]
        if verdict is None:
            continue
        best = next(
            line for line in desk.lines() if line["kind"] == verdict["best"] and line["model"] == model
        )
        prompts[model] = {
            "set_up": best["label"],
            "score": score(best),
            **limit(best),
            **pace(best),
            "chosen_on": best_prompt.said_where(verdict),
        }
    waited = {
        model: [measure.label(project, name) for name in ways]
        for model in dict.fromkeys(line["model"] for line in trained.values() if line["tests"])
        if (ways := other_prompts.left(desk.connection, project, model))
    }
    return {
        "use_case": project.name,
        "goal": project.goal,
        "how_an_answer_scores": project.rule_for_claude,
        "claude_can_write_new_examples": project.writable and not project.stays_here,
        "who_scores": _who_scores(project),
        "test_that_decides": {"name": game["name"], "games": game["games"], "its_limit": FEW_GAMES}
        if game
        else {
            "name": main.name,
            "messages": len(main.rows),
            **({"its_limit": main.caution} if main.caution else {}),
        },
        "versions_newest_first": [
            {
                "version": number,
                "model": trained[number]["model"],
                "method": catalogue.method(trained[number]["settings"]["method"]).name,
                "examples": trained[number]["examples"],
                **(
                    {**_on_games(trained[number]), "score_on_the_next_call": score(trained[number])}
                    if game
                    else {"score_on_the_test_that_decides": score(trained[number])}
                ),
                **limit(trained[number]),
                **pace(trained[number]),
                **({"real_loss": trained[number]["lost"]["fell"]} if trained[number]["lost"] else {}),
            }
            for number in numbers[:MOST_VERSIONS]
        ],
        "versions_not_shown": max(0, len(numbers) - MOST_VERSIONS),
        "best_prompt_measured_for_each_original_model": {
            model: best for model, best in prompts.items() if model not in waited
        },
        **({"prompts_not_scored_yet_so_the_best_is_unknown": waited} if waited else {}),
        "prompts_measured_before_training_on_messages_kept_aside": prompt_check.for_claude(
            desk.connection, desk.paths, project, writer=desk.writer
        ),
        "usual_settings": tuned(STARTING_SETTINGS.model_dump()),
        "approved_examples": len(
            examples.pool(desk.connection, project.id, writer=desk.writer, status="approved")
        ),
    }


def _version(desk: Desk, read: Read) -> tuple[str, dict]:
    line = desk.trained().get(read.version)
    if line is None:
        return f"Looked for version {read.version}", {"error": f"There is no version {read.version}"}
    steps = library.outputs(desk.connection, line["pipeline_id"], line["loop"])
    checked, points = steps.get("score", {}).get("validation"), _curve(desk, line)
    general = next((one for one in line["outside"] if one["id"] == measure.GENERAL_TEST), None)
    return f"Read version {read.version}: its settings, curve and scores", {
        "version": read.version,
        "model": line["model"],
        "method": catalogue.method(line["settings"]["method"]).name,
        "settings": tuned(line["settings"]),
        "examples_studied": line["examples"],
        "step_kept": line["kept_step"],
        "steps": line["steps"],
        "how_it_ended": line["ending"],
        "error_by_step": points,
        "training_minutes": round(line["training_seconds"] / 60, 1),
        "machine": line["machine"],
        "gpu_usd": line["gpu_usd"],
        "file_gb": None if line["bytes"] is None else round(line["bytes"] / 1e9, 2),
        **_on_games(line),
        "on_the_tests": _on_tests(desk, line),
        **({"limit_of_these_scores": line["flattered"]} if line["flattered"] else {}),
        "on_messages_kept_aside": None
        if checked is None
        else {
            "messages": len(checked["answers"]),
            **measure.answers_for_claude(desk.project, measure.TRAINED, checked["answers"]),
            **(
                {**by_kind(desk.project, checked["answers"]), "failed_answers": STAYS_HERE}
                if desk.project.stays_here
                else {
                    **by_topic(checked["answers"]),
                    "failed_answers": _failed(checked["answers"]),
                }
            ),
        },
        **({"real_loss": line["lost"]["fell"]} if line["lost"] else {}),
        "other_benchmarks": results.for_claude(desk.connection, desk.paths, desk.project, line),
        "general_questions": None
        if general is None
        else {
            "gap_is_real": general["gap"]["certain"],
            "measured_the_old_way": results.NO_FIGURES,
        }
        if general["once"]
        else {
            "score": percent(general["after"]),
            "a_gap_under_this_many_points_can_go_unseen": percent(general["gap"]["detectable"]),
            **_gap(
                desk,
                general["gap"],
                named=("general", "other abilities"),
                against=f"General questions, version {read.version} and its original",
            ),
        },
    }


def _curve(desk: Desk, line: dict) -> list[dict]:
    points = curve(desk.connection, line["pipeline_id"], line["loop"])
    every = -(-len(points) // MOST_POINTS) or 1
    kept = [point for index, point in enumerate(points) if "validation_loss" in point or index % every == 0]
    return [
        {
            "step": point["step"],
            "studied": point["loss"],
            **({"unseen": point["validation_loss"]} if "validation_loss" in point else {}),
        }
        for point in kept[-2 * MOST_POINTS :]
    ]


def _compare(desk: Desk, read: Read) -> tuple[str, dict]:
    trained, pair = desk.trained(), (read.version, read.other)
    missing = [number for number in pair if number not in trained]
    title = f"Compared versions {read.version} and {read.other}, answer by answer"
    if missing or read.version == read.other:
        return title, {"error": f"These are not two trained versions: {read.version} and {read.other}"}
    first, second = trained[read.version], trained[read.other]
    tests = []
    for test in desk.project.tests:
        entries = [line["tests"].get(test.id) for line in (first, second)]
        if None in entries:
            continue
        versus = library.against(desk.connection, entries[0]["key"], entries[1]["key"])
        tests.append(
            {
                "test": test.name,
                "decides_which_version_is_better": _decides(desk.project, test.id),
                "scores": [percent(entry["metrics"][desk.project.main_metric]) for entry in entries],
                **_limits_between((first, second), entries),
                "messages_better": versus["better"],
                "messages_worse": versus["worse"],
                **_gap(
                    desk,
                    versus,
                    named=(first["label"].lower(), second["label"].lower()),
                    against=f"{first['label']} against {second['label'].lower()}, {measure.lower(test.name)}",
                ),
            }
        )
    return title, {
        "first": read.version,
        "second": read.other,
        "a_positive_gap_means": f"version {read.version} is ahead",
        **_games_between(desk, first, second),
        "tests": tests,
        "a_gap_for_one_type_of_message": "is never tested, so it could always be chance",
    }


def _limits_between(lines: tuple[dict, dict], entries: list[dict]) -> dict:
    said = {
        line["label"]: limit
        for line, entry in zip(lines, entries, strict=True)
        for limit in measure.for_claude(entry).values()
    }
    return {"limit_of_the_studio": said} if said else {}


def _games_between(desk: Desk, first: dict, second: dict) -> dict:
    if library.game_of(desk.project) is None:
        return {}
    versus = library.games_between(desk.connection, desk.paths, desk.project, [first, second])
    if not versus:
        missing = [line["games"]["said"] for line in (first, second) if not line["games"]["played"]]
        return {"whole_games_that_decide": f"{'. '.join(missing)}. Nothing says yet which one is better."}
    names = (first["label"].lower(), second["label"].lower())
    return {
        "whole_games_that_decide": {
            "won": [line["games"]["won"] for line in (first, second)],
            "games": first["games"]["of"],
            "its_limit": FEW_GAMES,
            **_gap(desk, versus, named=names, against=f"{first['label']} against {names[1]}, whole games"),
        }
    }


def _examples(desk: Desk, _: Read) -> tuple[str, dict]:
    rows = examples.pool(desk.connection, desk.project.id, writer=desk.writer, status=None)
    approved = [row for row in rows if row["status"] == "approved"]
    asked = dict(desk.project.topics)
    states = Counter(row["status"] for row in rows)
    if desk.project.stays_here:
        return f"Counted {len(rows):,} examples", {"by_status": states, "about_them": STAYS_HERE}
    return f"Counted {len(rows):,} examples", {
        "by_status": states,
        "approved_by_topic": Counter(row["topic"] or "not given" for row in approved),
        "share_wanted_by_topic_in_percent": asked,
        "approved_by_language": Counter(row["language"] or "not given" for row in approved),
        "approved_by_a_person": sum(row["approved_by"] == "person" for row in approved),
        "notices": desk.project.notices(approved) if approved else [],
    }


def _runs(desk: Desk, _: Read) -> tuple[str, dict]:
    rows = desk.connection.execute(
        """SELECT id, status, reason, config, loop FROM pipelines WHERE project = ?
           ORDER BY created_at DESC LIMIT 10""",
        (desk.project.id,),
    ).fetchall()
    simulated = desk.writer == STAND_IN
    spent, held = ledger.committed(desk.connection, "fake" if simulated else "modal")
    training = [
        {
            "model": json.loads(row["config"])["model"],
            "error_by_step": _curve(desk, {"pipeline_id": row["id"], "loop": row["loop"]}),
        }
        for row in rows
        if row["status"] == "running" and engine.at_step(desk.connection, row["id"]) == "train"
    ]
    return "Read the last runs and what is left to spend", {
        "last_runs": [
            {
                "model": json.loads(row["config"])["model"],
                "state": "waits for the person" if row["status"] == "waiting" else row["status"],
                "at_step": engine.at_step(desk.connection, row["id"]),
                "reason": STAYS_HERE if desk.project.stays_here else row["reason"][:MOST_REFUSAL_CHARS],
            }
            for row in rows
        ],
        "training_in_progress": training,
        "gpu_usd_left": round(max(0.0, gpu_budget_usd() - spent - held), 2),
        "claude_usd_left": round(ledger.claude_left(desk.connection, STAND_IN if simulated else "claude"), 2),
    }


def _models(desk: Desk, _: Read) -> tuple[str, dict]:
    earlier = estimate.past(desk.connection)
    studied = examples.to_learn(desk.connection, desk.project.id, writer=desk.writer)
    count = len(studied) or desk.project.default_examples
    return "Read the models, methods, times and prices", {
        "for_this_many_examples_studied": count,
        "read_this_many_times_each": STARTING_SETTINGS.epochs,
        "models": [
            {
                "id": model.id,
                "size": model.parameters,
                "licence": model.licence,
                "one_training_with_lora": [
                    {
                        "machine": guess["gpu"],
                        "minutes": round(guess["expected_seconds"] / 60),
                        "usd_at_most": round(guess["worst_usd"], 2),
                        "measured_here": guess["measured"],
                    }
                    for guess in estimate.typical(
                        earlier,
                        model=model.id,
                        examples=count,
                        settings=STARTING_SETTINGS,
                        system=desk.project.training_prompt,
                        like=studied,
                        most_tokens=desk.project.most_tokens,
                    )
                    if guess["method"] == STARTING_SETTINGS.method
                ],
            }
            for model in catalogue.MODELS
        ],
        "methods": [
            {"id": method.id, "name": method.name, "about": method.line} for method in catalogue.METHODS
        ],
    }


def _test(desk: Desk, _: Read) -> tuple[str, dict]:
    project = desk.project
    if project.stays_here:
        return "Read how the tests are made, without their messages", {
            "tests": [{"name": test.name, "messages": len(test.rows)} for test in project.tests],
            "about_them": STAYS_HERE,
        }
    return "Read how the tests are made, without their messages", {
        "tests": [
            {
                "name": test.name,
                "about": test.note,
                "messages": len(test.rows),
            }
            for test in project.tests
        ],
        "topics_of_the_examples": [name for name, _ in project.topics],
    }


def _imports(desk: Desk, _: Read) -> tuple[str, dict]:
    """Counts only. A name, a label or a word of a conversation could be private, or an order to her."""
    found = []
    for held in drops.listed(desk.connection)[:IMPORTS_READ]:
        records = drops.records(desk.paths, held["id"])
        answers = [
            record["messages"][place]["text"]
            for record in records
            if record["group"] == share.USABLE
            for place in share.answers_in(record["messages"])
        ]
        calls = sum(usecase.is_call(answer) for answer in answers)
        found.append(
            {
                "formats": sorted({file["format"] for file in held["files"]}),
                "conversations": len(records),
                "conversations_by_state": Counter(record["group"] for record in records),
                "answers": {"tool calls": calls, "text": len(answers) - calls},
                "made_a_use_case": bool(held["project"]),
            }
        )
    title = f"Counted what is in {len(found)} imports" if found else "Looked for imported conversations"
    return title, {"imports": found, "about_them": STAYS_HERE}


def _inside(desk: Desk, read: Read) -> tuple[str, dict]:
    """The scores at each measured place of the line. Not one message or answer goes with them."""
    title, line = f"Read the measured points inside version {read.version}", desk.trained().get(read.version)
    if line is None:
        return title, {"error": f"There is no version {read.version}"}
    found = inside.read(desk.connection, desk.paths, desk.project, line["pipeline_id"], line["loop"])
    if found["status"] != "done":
        return title, {
            "measured": False,
            "why": found["cannot"] or found["reason"] or "The person did not ask for this measure",
            "who_can_start_it": "only the person, on the page of the version",
        }
    names = {look["name"]: look["title"] for group in found["looks"]["groups"] for look in group["looks"]}

    def said(place: dict) -> dict:
        return {
            "blocks_that_keep_their_training": place["blocks"],
            **{
                names[name]: f"{right} of {asked}, likely {percent(low)} to {percent(high)}%"
                for name, (right, asked, low, high) in place["scores"].items()
            },
        }

    ends = found["lines"][inside.FIRST][0], found["lines"][inside.FIRST][-1]
    return title, {
        "measured": True,
        "blocks": len(found["blocks"]["kinds"]),
        "messages_kept_aside": found["messages"],
        "the_original": said(ends[0]),
        "the_whole_version": said(ends[1]),
        "surely_changed": [names[name] for name, way in found["moved"].items() if way != 0],
        "kept_in_the_first_blocks_only": [said(place) for place in found["lines"][inside.FIRST][1:-1]],
        "kept_in_the_last_blocks_only": [said(place) for place in found["lines"][inside.LAST][1:-1]],
        "how_to_read_it": INSIDE_RULES,
    }


def _activations(desk: Desk, read: Read) -> tuple[str, dict]:
    title, line = f"Read the average activations of version {read.version}", desk.trained().get(read.version)
    if line is None:
        return title, {"error": f"There is no version {read.version}"}
    found = activations.for_claude(desk.paths, desk.project, line, open_message=desk.open_message)
    if found is None:
        return title, {"measured": False, "who_can_start_it": "only the person, on the page of the version"}
    return title, found


TOOLS: dict[str, Callable[[Desk, Read], tuple[str, dict]]] = {
    "version": _version,
    "compare": _compare,
    "examples": _examples,
    "runs": _runs,
    "models": _models,
    "test": _test,
    "imports": _imports,
    "inside": _inside,
    "activations": _activations,
}
ABOUT = {
    "version": "one trained version: settings, curve, scores, and types of messages kept aside (`version`)",
    "compare": "two trained versions, answer by answer, with the verdict on the gap (`version`, `other`)",
    "examples": "how many examples there are, by state, topic and language",
    "runs": "the last runs, the curve of a training in progress, why a run stopped, and the money left",
    "models": "the models and methods that can be trained here, with time, memory and price",
    "test": "how the tests are made, without any message",
    "imports": "how many imported conversations can be used, and how many answers are tool calls",
    "inside": "scores when only the first or last blocks of a version keep their training (`version`)",
    "activations": "how far the activations of a version are from the original's, in averages (`version`)",
}


def look(desk: Desk, asked: object) -> Looked:
    """Runs one tool, or says why it can't. A name outside the list runs nothing."""
    started = time.monotonic()
    try:
        read = Read.model_validate(asked)
    except ValidationError:
        name = str(asked.get("tool") if isinstance(asked, dict) else asked)[:40]
        refused = {"error": f"There is no tool named {name!r} here. The tools only read: {', '.join(TOOLS)}"}
        return Looked(title="Asked for something she may not do. Refused", found=refused, seconds=0.0)
    title, found = TOOLS[read.tool](desk, read)
    return Looked(title=title, found=found, seconds=round(time.monotonic() - started, 2))
