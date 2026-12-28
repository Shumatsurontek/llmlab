"""The score of a version, on the tests and on the messages kept aside."""

from __future__ import annotations

from studio import best_prompt, examples, gpu_job, llama, measure, other_prompts
from studio.asked import before
from studio.benchmarks import desk as benchmark_desk
from studio.benchmarks import offered
from studio.db import now, transaction
from studio.errors import Skipped, StepFailed
from studio.judging import rules as judging
from studio.measure import TRAINED
from studio.pipeline.context import Context
from studio.pipeline.jobs import _base_gguf, _job, _train_job
from studio.projects import Test
from studio.reader import judged_rows

VALIDATION = "validation"
VALIDATION_NAME = "Validation"
ON_VALIDATION = "This version is only scored on the messages kept aside"


def _baseline_keys(context: Context, rule: int, *, answers_only: bool = False) -> dict[tuple[str, str], str]:
    project, model = context.project, context.config["model"]
    same = {"model": model, "train_job": "", "rule": rule, "answers_only": answers_only}
    return {
        (test.id, name): measure.key(project, test=test, name=name, **same)
        for test in _tests(context)
        for name in measure.baselines(project, model)
    }


def _missing(context: Context) -> set[tuple[str, str]]:
    keys = _baseline_keys(context, context.project.rule_version)
    return {pair for pair, key in keys.items() if measure.find(context.connection, key) is None}


def _tests(context: Context) -> tuple[Test, ...]:
    """No test at all while versions are still being chosen between: only the messages kept aside decide."""
    return context.project.tests if context.config["score_tests"] else ()


def _validation_rows(context: Context, validation: list[dict]) -> list[dict]:
    everyone = [row for part in ("train", "validation") for row in examples.frozen(context.folder, part)]
    return judged_rows(context.project, validation, everyone)


def score(context: Context) -> dict:
    project, model, train_job = context.project, context.config["model"], _train_job(context)
    if project.judge_refusal:
        raise StepFailed(project.judge_refusal)
    unscored = _missing(context)
    missing = {(test, name) for test, name in unscored if name in measure.SCORED_IN_A_RUN}
    scores, saved = (
        _baseline_keys(context, rule, answers_only=answers)
        | {
            (test.id, TRAINED): measure.key(
                project,
                model=model,
                test=test,
                name=TRAINED,
                train_job=train_job,
                rule=rule,
                answers_only=answers,
            )
            for test in _tests(context)
        }
        for rule, answers in ((project.rule_version, False), (measure.FIRST_RULE, True))
    )
    general = {
        "original": measure.general_key(context.paths.projects, model=model, train_job=""),
        TRAINED: measure.general_key(context.paths.projects, model=model, train_job=train_job),
    }
    general_rows = measure.general_rows(context.paths.projects)
    general_task = offered.task(context.paths.projects, offered.GENERAL)
    if context.trainer.name == "fake":
        general_task["right"] = benchmark_desk.rights(offered.GENERAL, general_rows)
    validation = [
        {**row, "prompt": row["question"], **before(row)}
        for row in examples.frozen(context.folder, "validation")
    ]
    tasks = [
        {
            "key": scores[test.id, name],
            **measure.test_task(
                project, test, name, model, part=saved[test.id, name], scored=scores[test.id, name]
            ),
        }
        for test in sorted(_tests(context), key=lambda test: test.id != project.main_test)
        for name in measure.SCORED_IN_A_RUN
        if name == TRAINED or (test.id, name) in missing
    ]
    tasks += _reference_tasks(context)
    tasks.append(
        {
            "key": VALIDATION,
            "part": f"{_train_job(context)}-{VALIDATION}-{measure.ASIDE_RULE}",
            "rules": project.rules,
            "read_as": f"{_train_job(context)}-{VALIDATION}-{measure.ASIDE_RULE}"
            + (f"-{judging.named(project.rules)}" if project.ruled else ""),
            "label": VALIDATION_NAME,
            "variant": measure.set_up(project, TRAINED, model),
            "questions": [{"prompt": row["prompt"], **before(row)} for row in validation],
            "rows": _validation_rows(context, validation),
            "right": [row["answer"] for row in validation],
        }
    )
    context.save_inputs(
        {
            "tests": {test.id: len(test.rows) for test in _tests(context)},
            "measured": sorted({task["variant"]["name"] for task in tasks}),
            "reused": sorted(
                {name for test, name in scores if name != TRAINED and (test, name) not in unscored}
            ),
            "judge": measure.reader_name(project),
        }
    )
    reads = project.judge is not None and context.trainer.name != "fake"
    judge = str(measure.require_judge(project.judge)) if reads else ""
    result = gpu_job.run(
        context,
        lambda: _job(
            context,
            "score",
            "mac",
            {
                "server": "" if context.trainer.name == "fake" else llama.binary(),
                "base_gguf": str(_base_gguf(context)),
                "trained_gguf": context.outputs("export")["path"],
                "judge": judge,
                "judge_question": project.judge.question if project.judge else "",
                "form": project.form.name,
                "parts": str(context.paths.parts),
                "projects": str(context.paths.holding(project.id)),
                "project": project.id,
                "sampling": project.answer,
                "tasks": tasks,
                "general": {
                    "task": general_task,
                    "keys": general,
                    "subjects": [
                        name for name, key in general.items() if measure.find(context.connection, key) is None
                    ],
                },
                "skill": context.outputs("train").get("skill", 0.0),
            },
        ),
        download=lambda _: [],
    )
    measured = {entry["key"]: entry for entry in result["measured"]}
    named = {test.name: test for test in project.tests}
    graded_before_the_lock = [
        (
            task,
            named[task["label"]],
            *measure.grade_test(project, named[task["label"]], measured[task["key"]]),
        )
        for task in tasks[:-1]
    ]
    with transaction(context.connection):
        for task, test, metrics, answers in graded_before_the_lock:
            _save_measurement(
                context,
                task["key"],
                task["variant"]["name"],
                test.id,
                metrics,
                answers,
                measured[task["key"]],
            )
        for name, entry in result["general"].items():
            answers = offered.grade(offered.GENERAL, general_rows, entry["answers"])
            metrics = {"share": sum(answer["share"] for answer in answers) / len(answers), "studied": []}
            _save_measurement(
                context,
                general[name],
                name,
                measure.GENERAL_TEST,
                metrics,
                answers,
                entry,
                rule=offered.rule(offered.GENERAL),
            )
    metrics, answers = measure.grade_aside(project, validation, measured[VALIDATION])
    return {
        "main_metric": project.main_metric,
        "main_test": project.main_test,
        "tests": {
            test.id: {name: scores[test.id, name] for name in (*measure.baselines(project, model), TRAINED)}
            for test in _tests(context)
        },
        "test_rule": project.rule_version,
        "general": general,
        "validation": {
            "rule": measure.ASIDE_RULE,
            "metrics": metrics,
            "answers": answers,
        },
    }


def _reference_tasks(context: Context) -> list[dict]:
    """The judge also reads the answers that come with each test: nobody scores above what it recognises."""
    project, rule = context.project, context.project.rule_version
    if not project.judged:
        return []
    return [
        {
            "key": measure.reference_key(project, test, rule),
            "part": measure.reference_key(project, test, measure.FIRST_RULE),
            "label": test.name,
            "variant": {"name": measure.REFERENCE, "label": measure.REFERENCE_LABEL, "trained": False},
            "questions": measure.questions(test),
            "rows": measure.test_rows(project, test),
            "read_as": measure.reference_key(project, test, measure.FIRST_RULE),
            "rules": (),
            "given": [{"answer": row["reference"], "finished": True} for row in test.rows],
        }
        for test in _tests(context)
        if all(row.get("reference") for row in test.rows)
        and measure.find(context.connection, measure.reference_key(project, test, project.rule_version))
        is None
    ]


def _save_measurement(
    context: Context,
    key: str,
    name: str,
    test: str,
    metrics: dict,
    answers: list[dict],
    measured: dict,
    *,
    rule: int | None = None,
) -> None:
    own = name == TRAINED
    measure.save(
        context.connection,
        key,
        project=context.project.id,
        model=context.config["model"],
        name=name,
        test=test,
        pipeline_id=context.id if own else None,
        loop=context.loop if own else None,
        judge="a simulated judge" if context.trainer.name == "fake" else measure.reader_name(context.project),
        metrics=metrics,
        answers=answers,
        seconds=measured["seconds"],
        timed=measure.way_timed(measured),
        rule=rule or context.project.rule_version,
        at=now(),
    )


def compare(context: Context) -> dict:
    """The trained model against the plain prompt, or against the best one once it is chosen and scored,
    question by question. The choice and what it leaves to score then join the studio's queue."""
    if not context.config["score_tests"]:
        raise Skipped(ON_VALIDATION, {})
    project = context.project
    context.save_inputs({"tests": {test.id: len(test.rows) for test in project.tests}})
    scored = [context.outputs("score", loop) for loop in range(1, context.loop + 1)]
    model = context.config["model"]
    other_prompts.wait(context.connection, project, model)
    chosen = best_prompt.chosen(context.connection, project, model)
    return measure.comparison(context.connection, context.paths.projects, project, scored, chosen=chosen)
