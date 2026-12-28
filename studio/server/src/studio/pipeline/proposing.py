"""What Claude proposes for the next version."""

from __future__ import annotations

from functools import partial

from studio import best_prompt, catalogue, ledger, longer, measure
from studio.benchmarks import results
from studio.config import PREVIEW_OFF, previewing
from studio.db import now
from studio.errors import Refused, Skipped
from studio.limits import CLAUDE_READ_USD, MAX_PROPOSALS_PER_PROJECT
from studio.pilot import MAX_NEW_EXAMPLES, PILOTS
from studio.pipeline.context import Context
from studio.pipeline.figures import _gap, _percents, by_kind, by_topic, curve, percent
from studio.pipeline.jobs import _train_job
from studio.pipeline.pricing import make_plan
from studio.pipeline.scoring import ON_VALIDATION
from studio.pipeline.writing import _account, _claude, affordable
from studio.settings import TrainSettings, TunableSettings, ending

FAILED_SHOWN = 15
KEPT_ASIDE = "kept_aside"


def _tunable(settings: dict) -> dict:
    """What Claude may change. The person chooses which step is kept."""
    return {name: value for name, value in settings.items() if name in TunableSettings.model_fields}


def _whole_games(context: Context, taken: list[dict]) -> dict | None:
    number = context.connection.execute(
        "SELECT number FROM versions WHERE pipeline_id = ? AND loop = ?", (context.id, context.loop)
    ).fetchone()["number"]
    told = results.whole_games(context.project, number, taken)
    return told and {name: told[name] for name in ("said", "won", "original", "of") if name in told}


def propose(context: Context) -> dict:
    if not context.config["score_tests"]:
        raise Skipped(ON_VALIDATION, {})
    if previewing():
        raise Skipped(PREVIEW_OFF, {})
    used = context.connection.execute(
        """SELECT COUNT(*) AS n FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE s.name = 'propose' AND s.status = 'done' AND p.project = ? AND p.writer = ?""",
        (context.project.id, context.writer),
    ).fetchone()["n"]
    if used >= MAX_PROPOSALS_PER_PROJECT:
        raise Refused(f"This project has used its {MAX_PROPOSALS_PER_PROJECT} proposals")
    scored, compared = context.outputs("score"), context.outputs("compare")
    answers = scored["validation"]["answers"]
    private = context.project.stays_here
    fixed = private or not context.project.writable
    failed = [] if private else [row for row in answers if not row["passed"]][:FAILED_SHOWN]
    history = [
        {
            "version": loop,
            "settings": _tunable(context.outputs("price", loop)["settings"]),
            "training_method": catalogue.method(context.outputs("price", loop)["settings"]["method"]).name,
            "examples": context.outputs("approve", loop)["train"],
            "score": percent(next(e["score"] for e in compared["loops"] if e["loop"] == loop)),
        }
        for loop in range(1, context.loop)
    ]
    data, gap = context.outputs("approve"), measure.general_gap(compared["general"])
    place = {"pipeline_id": context.id, "loop": context.loop, "train_job": _train_job(context)}
    version = {**place, "model": context.config["model"]}
    read = (context.connection, context.paths, context.project, version)
    others, games = results.for_claude(*read), _whole_games(context, results.outside(*read))
    entries = {
        (test["id"], row["name"]): measure.find(context.connection, row["key"])
        for test in compared["tests"]
        for row in test["rows"]
    }
    estimated = longer.partly_estimated(context.connection, context.project)
    named = partial(longer.label_of, context.connection, context.project)
    evidence = {
        "goal": context.project.goal,
        "how_an_answer_scores": context.project.rule_for_claude,
        "model": context.config["model"],
        "settings": _tunable(context.outputs("price")["settings"]),
        "training_method": catalogue.method(context.outputs("price")["settings"]["method"]).name,
        "kept_step": context.outputs("train")["kept_step"],
        "steps": context.outputs("train")["steps"],
        "how_it_ended": ending(context.outputs("train"), context.outputs("price")["settings"]),
        "train_examples": data["train"],
        "validation_examples": data["validation"],
        "curve": curve(context.connection, context.id, context.loop),
        "main_metric": scored["main_metric"],
        "tests": [
            {
                "name": test["name"],
                "is_main": test["id"] == compared["main_test"] and games is None,
                "questions": test["questions"],
                "variants": {
                    row["label"]: {
                        **_percents(row["metrics"]),
                        "seconds_for_all_questions": row["seconds"]
                        if measure.same_clock(
                            entries[test["id"], row["name"]], entries[test["id"], measure.TRAINED]
                        )
                        else measure.TIMED_APART,
                        **(
                            {"time_is_partly_estimated": True}
                            if (named({**place, "variant": row["name"]}), version["model"], test["id"])
                            in estimated
                            else {}
                        ),
                        **measure.answers_for_claude(
                            context.project,
                            row["name"],
                            entries[test["id"], row["name"]]["answers"],
                        ),
                    }
                    for row in test["rows"]
                },
                **(
                    {
                        "best_baseline": measure.label(context.project, test["best"]),
                        "best_baseline_chosen_on": best_prompt.said_where(test),
                        "trained_against_best_baseline": _gap(test["versus"]),
                        "best_baseline_without_thinking": measure.label(context.project, test["fast"]),
                        "trained_against_best_baseline_without_thinking": _gap(test["versus_fast"]),
                    }
                    if measure.compared_with_best(test)
                    else {"compared_so_far": test["so_far"]["said"]}
                ),
            }
            for test in compared["tests"]
        ],
        "general_questions": {
            "questions": compared["general"]["questions"],
            **{name: percent(compared["general"][name]) for name in ("original", "trained")},
            "verdict": measure.verdict(gap["gain"], certain=gap["certain"]),
            "a_gap_under_this_many_points_can_go_unseen": percent(gap["detectable"]),
        },
        **({} if others is None else {"other_benchmarks": others}),
        **({} if games is None else {"whole_games": games}),
        "new_examples_at_most": affordable(
            context.connection,
            wanted=0 if fixed else MAX_NEW_EXAMPLES,
            left=ledger.claude_left(context.connection, _account(context)),
            project=context.project.id,
            writer=context.writer,
            writer_model=context.config["writer_model"],
            pilot_model=context.config["pilot_model"],
        )[0],
        "validation_scores": {
            **_percents(scored["validation"]["metrics"]),
            **measure.answers_for_claude(context.project, measure.TRAINED, answers),
        },
        "validation_by_type": by_kind(context.project, answers) if private else by_topic(answers),
        "failed_validation_answers": [{k: row[k] for k in ("question", "answer", "why")} for row in failed],
        "earlier_versions_of_this_run": history,
    }
    context.save_inputs(
        {"model": context.config["pilot_model"], "proposals_used": used, "chosen_on": KEPT_ASIDE}
    )
    pilot = PILOTS[context.writer]
    model = context.config["pilot_model"]
    reply = _claude(
        context,
        model,
        "proposal",
        CLAUDE_READ_USD,
        lambda limit: pilot.propose(
            evidence,
            model=model,
            config_dir=context.claude_dir(),
            max_usd=limit,
            should_stop=context.should_stop,
        ),
    )
    current = context.outputs("price")["settings"]
    settings = TrainSettings(**{**current, **reply.proposal.settings.model_dump()})
    plan = make_plan(context, settings)
    return {
        **reply.proposal.model_dump(),
        **({"new_examples": 0, "focus": ""} if fixed else {}),
        "settings": plan["settings"],
        "model": reply.model,
        "previous": current,
        "expected_usd": plan["expected_usd"],
        "worst_usd": plan["worst_usd"],
        "at": now(),
    }
