"""Finds the best prompt of an original model once a version has its first answer, then scores it.

A run scores the new version and the plain prompt, then it is over. What is left waits here, one job for each
prompt, in the studio's queue. Every prompt is first tried on messages kept aside from training. The tests
only see the best one, and the best that doesn't think. A training or a conversation goes first, and every
answer is kept on this disk, so that giving way or closing the studio loses nothing that was finished."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable

from studio import best_prompt, catalogue, estimate, llama, local_job, measure
from studio.config import Paths, previewing
from studio.db import dumps, now, transaction
from studio.errors import Refused
from studio.estimate import Span
from studio.limits import SCORE_MAX_SECONDS
from studio.projects import Project, Test
from studio.trainer import Job, Trainer
from studio.trainer.local import RESTARTED
from studio.trainer.mac import other_training

STEP = "other-prompts"
LONGER = "longer-answers"
GIVE_WAY = (STEP, LONGER)
FILE_SHARE = 0.53
MACHINE = "mac"
KIND = "score"
STARTING_SECONDS = 10
BUSY = ("waiting", "running")
STOPPED = "You stopped it."
NO_FILE = "The original's model file isn't on this Mac. It comes back with the next run on this model."
ALL_DONE = "The best prompt is already chosen and scored"
NOTHING = "Nothing is being scored"
NO_VERSION = "No version of this model has answered the tests. They stay closed until one does."


def _row(connection: sqlite3.Connection, project: Project, model: str) -> sqlite3.Row | None:
    return connection.execute(
        "SELECT * FROM other_prompts WHERE project = ? AND model = ?", (project.id, model)
    ).fetchone()


def _set(connection: sqlite3.Connection, project: Project, model: str, **fields) -> None:
    named = ", ".join(f"{name} = ?" for name in fields)
    connection.execute(
        f"UPDATE other_prompts SET {named} WHERE project = ? AND model = ?",
        (*fields.values(), project.id, model),
    )


def _key(project: Project, test: Test, name: str, model: str) -> str:
    return measure.key(project, model=model, test=test, name=name, train_job="", rule=project.rule_version)


def _unseen(connection: sqlite3.Connection, project: Project, model: str, names) -> list[str]:
    """Which of these prompts some test has not seen."""
    return [
        name
        for name in names
        if any(measure.find(connection, _key(project, test, name, model)) is None for test in project.tests)
    ]


def _wanted_on_tests(chosen: dict) -> list[str]:
    """The fast one first: it answers in seconds, and the one that thinks can take an hour."""
    return list(dict.fromkeys((measure.PLAIN, chosen["fast"], chosen["best"])))


def _next(connection: sqlite3.Connection, project: Project, model: str) -> tuple[str, list[str]]:
    """What comes now, on the messages kept aside or on the tests, and the prompts it still needs."""
    chosen = best_prompt.chosen(connection, project, model)
    if chosen is not None:
        return measure.ON_TEST, _unseen(connection, project, model, _wanted_on_tests(chosen))
    choice = best_prompt.opened(connection, project, model)
    return measure.ASIDE, best_prompt.unmeasured(project, model, choice)


def _settled(connection: sqlite3.Connection, project: Project, model: str) -> str:
    """Where the best prompt was chosen, when every version of this model is compared with it. Otherwise
    nothing."""
    told = [
        test for row in _compared(connection, project, model) for test in json.loads(row["outputs"])["tests"]
    ]
    if not told or not all(map(measure.compared_with_best, told)):
        return ""
    used = {test[name] for test in told for name in ("best", "fast")} | {measure.PLAIN}
    if _unseen(connection, project, model, used):
        return ""
    first = any(measure.how_chosen(test)["on"] == measure.ON_TEST for test in told)
    return measure.ON_TEST if first else measure.ASIDE


def left(connection: sqlite3.Connection, project: Project, model: str) -> list[str]:
    """The prompts to try or to score before every version of this model meets the best one."""
    return [] if _settled(connection, project, model) else _next(connection, project, model)[1]


def held_gb(connection: sqlite3.Connection) -> float:
    """The memory that comes back when the job at work gives way."""
    row = connection.execute(
        """SELECT model FROM other_prompts WHERE status = 'running'
           UNION ALL SELECT model FROM longer_answers WHERE status = 'running'"""
    ).fetchone()
    return 0.0 if row is None else catalogue.model(row["model"]).download_gb * FILE_SHARE


def wait(connection: sqlite3.Connection, project: Project, model: str) -> None:
    """After a run. What a person stopped stays stopped until they ask for it again."""
    if not _next(connection, project, model)[1]:
        return
    connection.execute(
        """INSERT INTO other_prompts (project, model, status, created_at) VALUES (?, ?, 'waiting', ?)
           ON CONFLICT (project, model) DO UPDATE SET status = 'waiting', reason = '', phase = '', way = '',
           stop_requested = 0, job = NULL, created_at = excluded.created_at WHERE status = 'done'""",
        (project.id, model, now()),
    )


def chosen_again(connection: sqlite3.Connection, paths: Paths, project: Project, model: str) -> None:
    """After a person measured the prompts: every version already read follows that choice."""
    if not _compared(connection, project, model):
        return
    refresh(connection, paths, project, model)
    wait(connection, project, model)


def go_on(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, model: str
) -> None:
    catalogue.model(model)
    row = _row(connection, project, model)
    if row is not None and row["status"] in BUSY:
        raise Refused("These prompts are already being scored")
    if not _compared(connection, project, model):
        raise Refused(NO_VERSION)
    if not _next(connection, project, model)[1]:
        raise Refused(ALL_DONE)
    if refusal := cannot(paths, trainer, project, model) or _no_choice(connection, project, model):
        raise Refused(refusal)
    connection.execute(
        """INSERT INTO other_prompts (project, model, status, created_at) VALUES (?, ?, 'waiting', ?)
           ON CONFLICT (project, model) DO UPDATE SET status = 'waiting', reason = '', phase = '', way = '',
           stop_requested = 0, job = NULL, created_at = excluded.created_at""",
        (project.id, model, now()),
    )


def stop(connection: sqlite3.Connection, project: Project, model: str) -> None:
    row = _row(connection, project, model)
    if row is None or row["status"] not in BUSY:
        raise Refused(NOTHING)
    if row["status"] == "waiting":
        _rest(connection, project, model, "stopped", STOPPED)
    else:
        _set(connection, project, model, stop_requested=1)


def _rest(connection, project: Project, model: str, status: str, reason: str = "") -> None:
    _set(connection, project, model, status=status, reason=reason, phase="", way="", job=None)


def _writer(connection: sqlite3.Connection, project: Project, model: str) -> str:
    """Whose examples the versions of this model learned from. Simulated ones never meet the others."""
    return _compared(connection, project, model)[-1]["writer"]


def _no_choice(connection: sqlite3.Connection, project: Project, model: str) -> str:
    """Why the best prompt can't be chosen on the messages kept aside, or nothing."""
    if best_prompt.chosen(connection, project, model) or best_prompt.opened(connection, project, model):
        return ""
    writer = _writer(connection, project, model)
    rows = best_prompt.messages(connection, project, writer=writer)
    return best_prompt.cannot(connection, project, rows, writer=writer)


def cannot(paths: Paths, trainer: Trainer, project: Project, model: str) -> str:
    if previewing():
        return "This is a copy of your data: nothing is scored here."
    if project.judge_refusal:
        return project.judge_refusal
    if trainer.name == "fake":
        return ""
    known = catalogue.model(model)
    if not paths.base_gguf(known.id, known.revision).is_file():
        return NO_FILE
    if project.judge is not None and not measure.judge_file(project.judge).is_file():
        return "The judge isn't on this Mac yet"
    if other_training():
        return "Another training is using this Mac. Go on when it ends."
    return trainer.unavailable(MACHINE)


def _one_way(connection: sqlite3.Connection, project: Project, model: str, name: str, questions: int) -> Span:
    """What one way takes on this Mac, its start included."""
    answer = estimate.answer_span(project, name, model, best_prompt.paces(connection, project, model))
    each = answer + Span.exactly(estimate.read_seconds(project))
    return Span.exactly(STARTING_SECONDS) + each.times(questions)


def _on_tests(connection: sqlite3.Connection, project: Project, model: str, names) -> Span:
    unseen = {
        name: sum(
            len(test.rows)
            for test in project.tests
            if measure.find(connection, _key(project, test, name, model)) is None
        )
        for name in _unseen(connection, project, model, names)
    }
    ways = (_one_way(connection, project, model, name, questions) for name, questions in unseen.items())
    return sum(ways, estimate.NO_TIME)


def span(
    connection: sqlite3.Connection, project: Project, model: str, stage: str, ways: list[str], messages: int
) -> Span:
    """The best prompt isn't known while it is being chosen: it may be the slowest, or the plain one, which a
    run scores by itself."""
    if stage == measure.ON_TEST:
        return _on_tests(connection, project, model, ways)
    usable, paces = measure.baselines(project, model), best_prompt.paces(connection, project, model)
    slow = {name: estimate.answer_span(project, name, model, paces).most for name in usable}
    fast = max((name for name in usable if name != "thinking"), key=slow.__getitem__)
    slowest = max(usable, key=slow.__getitem__)
    choosing = sum((_one_way(connection, project, model, name, messages) for name in ways), estimate.NO_TIME)
    then = _on_tests(connection, project, model, {fast, slowest})
    return choosing + Span(least=0.0, most=then.most)


def span_after_a_run(connection: sqlite3.Connection, project: Project, model: str, messages: int) -> Span:
    """What the best prompt will take after a first training, which scores the plain one itself."""
    stage, ways = _next(connection, project, model)
    after = [name for name in ways if stage == measure.ASIDE or name != measure.PLAIN]
    return span(connection, project, model, stage, after, messages)


def view(connection: sqlite3.Connection, project: Project, model: str) -> dict:
    """What is tried or scored now and what is left, for every page that speaks about the best prompt."""
    row, settled = _row(connection, project, model), _settled(connection, project, model)
    busy = row is not None and row["status"] in BUSY
    stage, ways = _next(connection, project, model)
    again = settled == measure.ON_TEST and not busy
    if settled and not busy and not again:
        ways = []
    chosen, choice = (found(connection, project, model) for found in (best_prompt.chosen, best_prompt.opened))
    cannot, messages = "", 0
    if chosen or choice:
        messages = chosen["messages"] if chosen else len(choice["messages"])
    elif ways:
        rows = best_prompt.messages(connection, project, writer=_writer(connection, project, model))
        cannot, messages = "" if busy else best_prompt.too_few(project, rows), len(rows)
    status = "done" if again or not ways else row["status"] if row and row["status"] != "done" else "stopped"
    whole = measure.baselines(project, model) if stage == measure.ASIDE else _wanted_on_tests(chosen)[1:]
    return {
        "status": status,
        "reason": row["reason"] if row and status == "stopped" else "",
        "phase": row["phase"] if row and status == "running" else "",
        "way": measure.label(project, row["way"]) if row and row["way"] and status == "running" else "",
        "left": [measure.label(project, name) for name in ways],
        "ways": len(whole),
        "stage": stage if ways else "",
        "messages": messages,
        "chosen_on": settled,
        "cannot": cannot,
        "time": span(connection, project, model, stage, ways, messages).rounded() if ways else None,
    }


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    row = connection.execute(
        """SELECT project, model FROM other_prompts WHERE status IN ('running', 'waiting')
           ORDER BY status = 'waiting', created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["model"], 0, row["project"])


def _tasks_aside(connection: sqlite3.Connection, project: Project, model: str, name: str) -> list[dict]:
    """The first prompt freezes the messages, so that all of them answer the same ones."""
    choice = best_prompt.opened(connection, project, model)
    if choice is None:
        writer = _writer(connection, project, model)
        choice = best_prompt.open_one(connection, project, model, writer=writer)
    rows, read, made = choice["messages"], choice["read"], choice["digest"]
    return [best_prompt.task(project, model, name, rows=rows, read=read, made=made)]


def _tasks(connection: sqlite3.Connection, project: Project, model: str, name: str) -> list[dict]:
    tests = sorted(project.tests, key=lambda test: test.id != project.main_test)
    answers = {"model": model, "name": name, "train_job": "", "rule": measure.FIRST_RULE}
    return [
        {
            "key": key,
            **measure.test_task(
                project,
                test,
                name,
                model,
                part=measure.key(project, test=test, answers_only=True, **answers),
                scored=key,
            ),
        }
        for test in tests
        for key in [_key(project, test, name, model)]
        if measure.find(connection, key) is None
    ]


def _job(paths: Paths, trainer: Trainer, project: Project, model: str, tasks: list[dict]) -> Job:
    known, real = catalogue.model(model), trainer.name != "fake"
    return Job(
        id=f"{project.id[:24]}-0-{STEP}-{uuid.uuid4().hex[:6]}",
        kind=KIND,
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=SCORE_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "server": llama.binary() if real else "",
            "base_gguf": str(paths.base_gguf(known.id, known.revision)),
            "trained_gguf": "",
            "judge": str(measure.require_judge(project.judge)) if real and project.judge else "",
            "judge_question": project.judge.question if project.judge else "",
            "form": project.form.name,
            "parts": str(paths.parts),
            "projects": str(paths.holding(project.id)),
            "project": project.id,
            "sampling": project.answer,
            "tasks": tasks,
            "general": {"keys": {"original": "", "trained": ""}, "subjects": []},
            "skill": 0.0,
        },
    )


def work_one(
    connection: sqlite3.Connection,
    paths: Paths,
    trainer: Trainer,
    project: Project,
    asked,
    *,
    wanted_elsewhere: Callable[[], bool],
) -> None:
    """Tries or scores one prompt to its end, then goes back to the queue, so that whatever the person started
    passes.

    When something is wanted in the middle, the job ends at once and this prompt goes on later from its last
    answer."""
    model, gave_way = asked[0], False
    row = _row(connection, project, model)
    assert row is not None and row["status"] in BUSY, "only what is in the queue is worked on"

    def read(events: list[dict]) -> None:
        if phases := [event["name"] for event in events if event["type"] == "phase"]:
            _set(connection, project, model, phase=phases[-1])

    def ends() -> bool:
        nonlocal gave_way
        if _row(connection, project, model)["stop_requested"]:
            return True
        gave_way = wanted_elsewhere()
        return gave_way

    try:
        if row["status"] == "running":
            held = local_job.take_back(connection, trainer, row["job"])
        else:
            stage, ways = _next(connection, project, model)
            if not ways:
                return _rest(connection, project, model, "done")
            if refusal := cannot(paths, trainer, project, model) or (
                stage == measure.ASIDE and _no_choice(connection, project, model)
            ):
                raise local_job.Ended(refusal)
            with local_job.preparing():
                asks = _tasks_aside if stage == measure.ASIDE else _tasks
                job = _job(paths, trainer, project, model, asks(connection, project, model, ways[0]))
            choice = best_prompt.opened(connection, project, model) if stage == measure.ASIDE else None
            held = local_job.start(
                connection,
                trainer,
                job,
                owner=f"{STEP}-{project.id}",
                loop=0,
                step=STEP,
                keep=lambda held: _set(
                    connection, project, model, status="running", way=ways[0], job=dumps(held), reason=""
                ),
                way=ways[0],
                stage=stage,
                made=choice["digest"] if choice else "",
            )
        if held is None:
            return None
        update = local_job.follow(connection, trainer, held, stopped=ends, read=read)
    except local_job.Ended as error:
        asked_to_stop = _row(connection, project, model)["stop_requested"]
        again = not asked_to_stop and (gave_way or str(error) in (RESTARTED, local_job.CLOSED))
        return _rest(connection, project, model, *(("waiting",) if again else ("stopped", str(error))))
    with transaction(connection):
        if held.get("stage", measure.ON_TEST) == measure.ASIDE:
            (measured,) = update.result["measured"]
            best_prompt.keep(connection, project, model, held["made"], held["way"], measured)
        else:
            _keep(connection, trainer, project, model, held["way"], update.result)
        refresh(connection, paths, project, model)
        stopped = _row(connection, project, model)["stop_requested"]
        more = _next(connection, project, model)[1]
        rest = ("done",) if not more else ("stopped", STOPPED) if stopped else ("waiting",)
        _rest(connection, project, model, *rest)


def _keep(connection, trainer: Trainer, project: Project, model: str, way: str, result: dict) -> None:
    """Rules that changed since the job was sent give other names to its scores: those are asked again."""
    tests = {_key(project, test, way, model): test for test in project.tests}
    graded = [
        (entry, tests[entry["key"]], *measure.grade_test(project, tests[entry["key"]], entry))
        for entry in result["measured"]
        if entry["key"] in tests
    ]
    for entry, test, metrics, answers in graded:
        measure.save(
            connection,
            entry["key"],
            project=project.id,
            model=model,
            name=way,
            test=test.id,
            pipeline_id=None,
            loop=None,
            judge="a simulated judge" if trainer.name == "fake" else measure.reader_name(project),
            metrics=metrics,
            answers=answers,
            seconds=entry["seconds"],
            timed=measure.way_timed(entry),
            rule=project.rule_version,
            at=now(),
        )


def _compared(connection: sqlite3.Connection, project: Project, model: str) -> list[sqlite3.Row]:
    return connection.execute(
        """SELECT s.rowid, s.pipeline_id, s.loop, s.outputs, p.writer FROM steps s
           JOIN pipelines p ON p.id = s.pipeline_id
           WHERE p.project = ? AND s.name = 'compare' AND s.status = 'done'
             AND json_extract(p.config, '$.model') = ? ORDER BY s.rowid""",
        (project.id, model),
    ).fetchall()


def _asked_as_today(connection: sqlite3.Connection, project: Project, model: str, scored: dict) -> bool:
    """A run scored with other prompts keeps what it said: today's choice isn't about them."""
    return all(
        scored["tests"].get(test.id, {}).get(name) == _key(project, test, name, model)
        for test in project.tests
        for name in measure.baselines(project, model)
    )


def refresh(connection: sqlite3.Connection, paths: Paths, project: Project, model: str) -> None:
    """Every finished run now says what the best prompt changes, once it is chosen and scored. `first_answer`
    names the tests where a proposal only knew the plain prompt, and `before` keeps the comparison it read
    when the best prompt was still chosen on the test."""
    chosen = best_prompt.chosen(connection, project, model)
    for row in _compared(connection, project, model):
        known = json.loads(row["outputs"])
        scored = [
            json.loads(entry["outputs"])
            for entry in connection.execute(
                """SELECT outputs FROM steps WHERE pipeline_id = ? AND name = 'score' AND loop <= ?
                   ORDER BY loop""",
                (row["pipeline_id"], row["loop"]),
            )
        ]
        if not _asked_as_today(connection, project, model, scored[-1]):
            continue
        fresh = measure.comparison(connection, paths.projects, project, scored, chosen=chosen)
        first = [test["id"] for test in known["tests"] if not measure.compared_with_best(test)]
        if not first and not all(map(measure.compared_with_best, fresh["tests"])):
            continue
        told = {**known, "tests": fresh["tests"]}
        if first:
            told["first_answer"] = known.get("first_answer") or first
        elif [measure.how_chosen(test) for test in known["tests"]] != [
            measure.how_chosen(test) for test in fresh["tests"]
        ]:
            told["before"] = known.get("before", known)
        connection.execute("UPDATE steps SET outputs = ? WHERE rowid = ?", (dumps(told), row["rowid"]))
