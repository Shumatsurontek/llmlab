"""The person's check of the judge: it reads answers, the person says which ones they would send, and the
studio counts how often the two agree. The judge only scores with rules that the person put in use.

The answers come from the examples and never from a test. The judge's opinion leaves the server at the end."""

from __future__ import annotations

import json
import math
import random
import shutil
import sqlite3
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from studio import catalogue, examples, gpu_job, ledger, library, llama, measure
from studio.asked import before
from studio.checks import normalise
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.errors import Refused, StepFailed, StudioError
from studio.judging import again
from studio.judging import rules as judging
from studio.limits import (
    BATTERY_CHECK_SECONDS,
    JUDGE_AGAIN_MAX_SECONDS,
    JUDGE_CARDS,
    JUDGE_CHECK_MAX_SECONDS,
    JUDGE_CHECK_MESSAGES,
    JUDGE_ENOUGH,
    JUDGE_LEAST_CARDS,
    JUDGE_LEAST_MESSAGES,
    JUDGE_NEW_CARDS,
    JUDGE_NEW_ENOUGH,
    JUDGE_ORIGINAL_ANSWERS,
    JUDGE_RIGHT_ANSWERS,
    JUDGE_RULES,
    JUDGE_SWAPPED_ANSWERS,
)
from studio.projects import Project, load_project, read_project
from studio.trainer import FINAL_STATES, ConnectionLost, Job, Trainer
from studio.writer import writer_of

STEP = "judge"
MACHINE = "mac"
YES, NO, SKIP = "yes", "no", "skip"
SAYS = (YES, NO, SKIP)
FIRST, NEW = "first", "new"
MODEL_SET_UPS = ("examples", "original")
DATA = "data"
READ, SCORE = "read", "score"
BUSY = ("waiting", "running")
SAMPLES = 3


def _row(connection: sqlite3.Connection, project: Project) -> dict | None:
    found = connection.execute(
        """SELECT * FROM judge_checks WHERE project = ? AND state != 'dropped'
           ORDER BY created_at DESC LIMIT 1""",
        (project.id,),
    ).fetchone()
    if found is None:
        return None
    return {
        **dict(found),
        **{name: json.loads(found[name]) for name in ("wanted", "rules", "pool", "rounds")},
    }


def _busy(row: dict | None) -> bool:
    return row is not None and row["state"] in BUSY


def _open(connection: sqlite3.Connection, project: Project) -> dict:
    row = _row(connection, project)
    if row is None or row["state"] != "open":
        raise Refused("There is no answer to check now")
    return row


def _set(connection: sqlite3.Connection, check_id: str, **fields) -> None:
    named = ", ".join(f"{name} = ?" for name in fields)
    values = [
        value if isinstance(value, str | int | float | None) else dumps(value) for value in fields.values()
    ]
    connection.execute(f"UPDATE judge_checks SET {named} WHERE id = ?", (*values, check_id))


def _model(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project) -> str:
    """The original that writes answers to check: the last one this use case trained, or any on this Mac."""
    used = [
        json.loads(row["config"])["model"]
        for row in connection.execute(
            "SELECT config FROM pipelines ORDER BY project = ? DESC, created_at DESC", (project.id,)
        )
    ]
    everyone = dict.fromkeys([*used, *(model.id for model in catalogue.MODELS)])
    for name in everyone:
        model = catalogue.model(name)
        if trainer.name == "fake" or paths.base_gguf(model.id, model.revision).is_file():
            return name
    return ""


def _messages(
    connection: sqlite3.Connection, trainer: Trainer, project: Project, seen: set[str]
) -> list[dict]:
    """One example per message, none that a check showed before and none that the prompt already shows."""
    shown = {normalise(question) for question, _ in project.baseline_examples} | seen
    found: dict[str, dict] = {}
    for row in examples.pool(connection, project.id, writer=writer_of(trainer.name), status=None):
        name = normalise(row["question"])
        if row["status"] != "rejected" and name not in shown:
            found.setdefault(name, row)
    return list(found.values())


def _cannot(connection, paths: Paths, trainer: Trainer, project: Project) -> str:
    """Why no check can start, or nothing."""
    if len(_messages(connection, trainer, project, set())) < JUDGE_LEAST_MESSAGES:
        return f"A check needs {JUDGE_LEAST_MESSAGES} different messages in your examples."
    if not _model(connection, paths, trainer, project):
        return (
            "The answers to check come from a model before its training, and none is on this Mac yet. Your "
            "first run brings one. Until then its score shows as not checked yet."
        )
    return ""


def _not_now(trainer: Trainer, project: Project) -> str:
    if trainer.name == "fake":
        return ""
    if not measure.judge_file(project.judge).is_file():
        return "The judge isn't on this Mac yet"
    return trainer.unavailable(MACHINE)


def _no_run(connection: sqlite3.Connection, project: Project) -> None:
    if connection.execute(
        "SELECT 1 FROM pipelines WHERE project = ? AND status = 'running'", (project.id,)
    ).fetchone():
        raise Refused("A run of this use case is going on. Change the judge once it ends.")


def _queue(connection, project: Project, *, model: str, work: str, wanted: dict) -> str:
    check_id = uuid.uuid4().hex
    connection.execute(
        """INSERT INTO judge_checks (id, project, model, state, work, wanted, created_at)
           VALUES (?, ?, ?, 'waiting', ?, ?, ?)""",
        (check_id, project.id, model, work, dumps(wanted), now()),
    )
    return check_id


def read_answers(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, rules: list[str]
) -> None:
    """Starts a check, or reads the same answers again after a rule changed."""
    kept = judging.tidy(rules)
    row = _row(connection, project)
    if _busy(row):
        raise Refused("The judge is already at work")
    if judging.barred(project.verdicts, kept) == judging.LOST:
        raise Refused(judging.LOST)
    refusal = _cannot(connection, paths, trainer, project) or _not_now(trainer, project)
    if refusal:
        raise Refused(refusal)
    if row is not None and row["pool"] and row["state"] in ("open", "used"):
        if judging.same(row["rules"], kept):
            raise Refused("The judge has read the answers with these very rules")
        if row["rounds"]["given"]:
            _set(
                connection,
                row["id"],
                state="waiting",
                work=READ,
                wanted={"rules": kept, "again": True},
                reason="",
                stop_requested=0,
                job=None,
            )
            return
    with transaction(connection):
        _drop(connection, project)
        model = _model(connection, paths, trainer, project)
        _queue(connection, project, model=model, work=READ, wanted={"rules": kept, "again": False})


def _drop(connection: sqlite3.Connection, project: Project) -> None:
    connection.execute("UPDATE judge_checks SET state = 'dropped' WHERE project = ?", (project.id,))


def start_over(connection: sqlite3.Connection, project: Project) -> None:
    """Leaves the check aside. The rules in use stay."""
    if _busy(_row(connection, project)):
        raise Refused("Stop the judge first")
    _drop(connection, project)


def stop(connection: sqlite3.Connection, project: Project) -> None:
    row = _row(connection, project)
    if not _busy(row):
        raise Refused("The judge isn't at work")
    if row["state"] == "waiting":
        _ended(connection, row, "You stopped it.")
    else:
        _set(connection, row["id"], stop_requested=1)


def _ended(connection: sqlite3.Connection, row: dict, reason: str) -> None:
    """Without its new reading, a check goes back to what it held before."""
    state = "open" if row["pool"] else "stopped"
    _set(connection, row["id"], state=state, reason=reason, phase="", job=None, ended_at=now())


# The cards


def _passes(answer: dict) -> bool:
    return not answer["broken"]


def _draw(pool: list[dict], *, passed: bool, wanted: int, taken: set[int], rng: random.Random) -> list[int]:
    """Answers written by a model first. One card per message, so that no answer gives another away."""
    asked = {normalise(pool[index]["question"]) for index in taken}
    places = [index for index in range(len(pool)) if index not in taken and _passes(pool[index]) == passed]
    rng.shuffle(places)
    places.sort(key=lambda index: pool[index]["by"] == DATA)
    drawn: list[int] = []
    for index in places:
        name = normalise(pool[index]["question"])
        if len(drawn) < wanted and name not in asked:
            asked.add(name)
            drawn.append(index)
    return drawn


def _deal(pool: list[dict], wanted: int, taken: set[int], seed: str) -> list[int]:
    """Half of them passed and half didn't, mixed. Nothing when there are not enough of each."""
    rng, half = random.Random(seed), wanted // 2
    passed = _draw(pool, passed=True, wanted=half, taken=taken, rng=rng)
    refused = _draw(pool, passed=False, wanted=half, taken=taken | set(passed), rng=rng)
    if len(passed) < half or len(refused) < half:
        return []
    cards = [*passed, *refused]
    rng.shuffle(cards)
    return cards


def _now(rounds: dict) -> str:
    return NEW if rounds[NEW] else FIRST


def _left(rounds: dict) -> list[int]:
    return [index for index in rounds[_now(rounds)] if str(index) not in rounds["given"]]


def _another(row: dict, index: int) -> int | None:
    """A new card that the judge read the same way, for one that the person can't tell."""
    found = _draw(
        row["pool"],
        passed=_passes(row["pool"][index]),
        wanted=1,
        taken=set(row["rounds"]["shown"]),
        rng=random.Random(f"{row['id']}-{index}"),
    )
    return found[0] if found else None


def _replace(row: dict, indexes: list[int]) -> bool:
    rounds, moved = row["rounds"], False
    for index in indexes:
        other = _another(row, index)
        if other is not None:
            cards = rounds[_now(rounds)]
            cards[cards.index(index)] = other
            rounds["shown"].append(other)
            moved = True
    return moved


def answer(
    connection: sqlite3.Connection, paths: Paths, project: Project, *, card: int, says: str, rule: int | None
) -> None:
    assert says in SAYS, f"{says!r} is not an answer"
    row = _open(connection, project)
    rounds = row["rounds"]
    if card not in _left(rounds):
        raise Refused("This answer is no longer among those to check")
    if says == NO and rule is not None and not 1 <= rule <= len(row["rules"]):
        raise Refused("There is no such rule")
    named = row["rules"][rule - 1] if says == NO and rule is not None else ""
    rounds["given"][str(card)] = {"says": says, "rule": named}
    if says == SKIP and rounds[NEW]:
        _replace(row, [card])
    _record(paths, project, row)
    _set(connection, row["id"], rounds=rounds)


def back(connection: sqlite3.Connection, project: Project) -> None:
    row = _open(connection, project)
    rounds = row["rounds"]
    if not _left(rounds):
        raise Refused("You have seen the result, so your answers can't change")
    done = [index for index in rounds[_now(rounds)] if str(index) in rounds["given"]]
    if done:
        del rounds["given"][str(done[-1])]
        _set(connection, row["id"], rounds=rounds)


def more(connection: sqlite3.Connection, project: Project) -> None:
    """Other answers for those that the person couldn't tell."""
    row = _open(connection, project)
    rounds = row["rounds"]
    if not _left(rounds) and _result(row)["complete"]:
        raise Refused("You have seen the result, so your answers can't change")
    skipped = [
        index for index in rounds[_now(rounds)] if rounds["given"].get(str(index), {}).get("says") == SKIP
    ]
    if not _replace(row, skipped):
        raise Refused("There is no other answer to show. Start a new check.")
    _set(connection, row["id"], rounds=rounds)


def new_cards(connection: sqlite3.Connection, project: Project) -> None:
    row = _open(connection, project)
    rounds = row["rounds"]
    if not rounds["again"] or rounds[NEW] or _left(rounds):
        raise Refused("New answers come once, after a rule changed")
    if judging.barred(project.verdicts, row["rules"]) == judging.LOST:
        raise Refused(judging.LOST)
    cards = _deal(row["pool"], JUDGE_NEW_CARDS, set(rounds["shown"]), f"{row['id']}-{len(rounds['shown'])}")
    if not cards:
        raise Refused("There are not enough answers that you haven't seen. Start a new check.")
    rounds[NEW] = cards
    rounds["shown"] += cards
    _set(connection, row["id"], rounds=rounds)


# The count


def _counted(row: dict, cards: list[int]) -> tuple[list[tuple[int, bool, bool]], int, int]:
    """For each answer the person could tell: its place, whether they would send it, whether it passed."""
    given = row["rounds"]["given"]
    told = [
        (index, given[str(index)]["says"] == YES, _passes(row["pool"][index]))
        for index in cards
        if given.get(str(index), {}).get("says") in (YES, NO)
    ]
    return told, sum(you == judge for _, you, judge in told), len(told)


def _result(row: dict) -> dict:
    rounds = row["rounds"]
    fresh = bool(rounds[NEW])
    told, agreed, of = _counted(row, rounds[_now(rounds)])
    wanted, enough = (JUDGE_NEW_CARDS, JUDGE_NEW_ENOUGH) if fresh else (JUDGE_CARDS, JUDGE_ENOUGH)
    needed = enough if fresh else math.ceil(enough / wanted * of)
    complete = of == wanted if fresh else of >= JUDGE_LEAST_CARDS
    apart = [(index, you, judge) for index, you, judge in told if you != judge]
    return {
        "agreed": agreed,
        "of": of,
        "wanted": wanted,
        "enough": needed,
        "complete": complete,
        "short": complete and agreed < needed,
        "ok": complete and agreed >= needed and (fresh or not rounds["again"]),
        "too_kind": sum(judge for _, _, judge in apart),
        "too_strict": sum(you for _, you, _ in apart),
        "apart": [
            {
                **{name: row["pool"][index][name] for name in ("question", "answer", "right")},
                "you": YES if you else NO,
                "your_rule": rounds["given"][str(index)]["rule"],
                "broken": row["pool"][index]["broken"],
            }
            for index, you, _ in (apart if complete or fresh else [])
        ],
    }


def _verdict(row: dict) -> dict | None:
    """What a finished check says of its rules. Reading the same answers again can refuse new rules and never
    accept them, since the person wrote these rules while looking at the answers."""
    if _left(row["rounds"]):
        return None
    result, fresh = _result(row), bool(row["rounds"][NEW])
    lost = result["of"] - result["agreed"] > JUDGE_NEW_CARDS - JUDGE_NEW_ENOUGH if fresh else result["short"]
    if not lost and not result["ok"]:
        return None
    counted = {name: result[name] for name in ("agreed", "of")}
    first = _counted(row, row["rounds"][FIRST])
    return {
        "rules": row["rules"],
        **({"agreed": first[1], "of": first[2]} if result["ok"] else counted),
        "then": counted if fresh and result["ok"] else None,
        "seconds": row["seconds"],
        "ok": result["ok"],
    }


def _record(paths: Paths, project: Project, row: dict) -> None:
    """Every finished check is kept for good, whatever happens to its answers next."""
    verdict = _verdict(row)
    if verdict is not None:
        held = judging.load(_folder(paths, project))
        _save(paths, project, replace(held, verdicts=(*held.verdicts, verdict)))


# Putting rules in use


def _folder(paths: Paths, project: Project) -> Path:
    return paths.holding(project.id) / project.id


def _save(paths: Paths, project: Project, held: judging.Held) -> None:
    judging.save(_folder(paths, project), held)
    load_project.cache_clear()


def use(
    connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, rules: list[str] | None
) -> None:
    """The rules of a finished check, or other rules that nobody checked. Versions already scored are read
    again first, and nothing changes until the last answer is read."""
    row = _row(connection, project)
    if _busy(row):
        raise Refused("The judge is already at work")
    _no_run(connection, project)
    if rules is None:
        row = _open(connection, project)
        if _verdict(row) is None:
            raise Refused("This check isn't finished")
        kept = row["rules"]
    else:
        kept = judging.tidy(rules)
        if tuple(kept) == project.rules:
            raise Refused("These rules are already in use")
    refusal = judging.barred(project.verdicts, kept)
    if refusal:
        raise Refused(refusal)
    held = judging.Held(rules=tuple(kept), verdicts=project.verdicts, earlier=project.earlier)
    if held.rules == project.rules or not again.scored(connection, project):
        if rules is None:
            _set(connection, row["id"], state="used", reason="")
        else:
            _drop(connection, project)
        _save(paths, project, held)
        return
    refusal = _not_now(trainer, project)
    if refusal:
        raise Refused(refusal)
    wanted = {"rules": list(held.rules)}
    if rules is None:
        fields = {"state": "waiting", "work": SCORE, "wanted": wanted, "stop_requested": 0, "job": None}
        _set(connection, row["id"], **fields, reason="")
        return
    with transaction(connection):
        _drop(connection, project)
        _queue(connection, project, model="", work=SCORE, wanted=wanted)


# The work, in the studio's own queue


def next_asked(connection: sqlite3.Connection) -> tuple[str, int, str] | None:
    row = connection.execute(
        """SELECT id, project FROM judge_checks WHERE state IN ('running', 'waiting')
           ORDER BY state = 'waiting', created_at LIMIT 1"""
    ).fetchone()
    return None if row is None else (row["id"], 0, row["project"])


def _reading_tasks(
    connection, trainer: Trainer, row: dict, project: Project
) -> tuple[list[dict], list[dict]]:
    """What the judge reads, and the answers it is about, in the same order."""
    rules = tuple(row["wanted"]["rules"])
    if row["wanted"]["again"]:
        entries = [{**entry, "broken": None} for entry in row["pool"]]
        return [_given_task(row, "again", entries, rules)], entries
    rng, seen = random.Random(row["id"]), _shown_before(connection, project)
    messages = _messages(connection, trainer, project, seen)
    if len(messages) < JUDGE_LEAST_MESSAGES:
        messages = _messages(connection, trainer, project, set())
    rng.shuffle(messages)
    asked, others = messages[:JUDGE_CHECK_MESSAGES], messages[JUDGE_CHECK_MESSAGES:]
    tasks, entries = [], []
    for name, rows in zip(MODEL_SET_UPS, (asked, asked[:JUDGE_ORIGINAL_ANSWERS]), strict=True):
        tasks.append(_model_task(row, project, name, rows, rules))
        entries += [_entry(one, by=name) for one in rows]
    given = [_entry(one, by=DATA, answer=one["answer"]) for one in others[:JUDGE_RIGHT_ANSWERS]]
    lent = others[JUDGE_RIGHT_ANSWERS:][:JUDGE_SWAPPED_ANSWERS] or others[:JUDGE_SWAPPED_ANSWERS]
    given += [
        _entry(one, by=DATA, answer=lent[place - 1]["answer"])
        for place, one in enumerate(lent)
        if len(lent) > 1 and normalise(lent[place - 1]["answer"]) != normalise(one["answer"])
    ]
    tasks.append(_given_task(row, "given", given, rules))
    return tasks, entries + given


def _shown_before(connection: sqlite3.Connection, project: Project) -> set[str]:
    found = connection.execute(
        "SELECT pool, rounds FROM judge_checks WHERE project = ? AND state = 'dropped'", (project.id,)
    ).fetchall()
    shown = set()
    for row in found:
        pool, rounds = json.loads(row["pool"]), json.loads(row["rounds"])
        shown |= {normalise(pool[index]["question"]) for index in rounds["shown"]} if rounds else set()
    return shown


def _entry(row: dict, *, by: str, answer: str = "") -> dict:
    return {
        "question": row["question"],
        **before(row),
        "right": row["answer"],
        "answer": answer,
        "finished": True,
        "by": by,
        "broken": None,
    }


def _task(row: dict, name: str, entries: list[dict], rules: tuple[str, ...]) -> dict:
    part = f"judge-{row['id']}-{name}"
    return {
        "key": name,
        "part": part if name != "again" else f"{part}-{judging.named(rules)}",
        "read_as": f"{part}-{judging.named(rules)}",
        "questions": [{"prompt": entry["question"], **before(entry)} for entry in entries],
        "rows": [{"id": index, "reference": entry["right"]} for index, entry in enumerate(entries)],
        "right": [entry["right"] for entry in entries],
        "rules": rules,
    }


def _model_task(row: dict, project: Project, name: str, rows: list[dict], rules: tuple[str, ...]) -> dict:
    return {
        **_task(row, name, [_entry(one, by=name) for one in rows], rules),
        "label": f"{len(rows)} messages of your examples",
        "variant": measure.set_up(project, name, row["model"]),
    }


def _given_task(row: dict, name: str, entries: list[dict], rules: tuple[str, ...]) -> dict:
    return {
        **_task(row, name, entries, rules),
        "label": f"{len(entries)} answers",
        "variant": {"name": measure.REFERENCE, "label": "Already written", "trained": False},
        "given": [{name: entry[name] for name in ("answer", "finished")} for entry in entries],
    }


def _target(paths: Paths, row: dict, project: Project) -> Project:
    held = judging.Held(rules=tuple(row["wanted"]["rules"]), verdicts=project.verdicts)
    return read_project(paths.holding(project.id), project.id, held)


def _make_job(paths: Paths, trainer: Trainer, project: Project, row: dict, tasks: list[dict]) -> Job:
    real = trainer.name != "fake"
    model = catalogue.model(row["model"]) if row["model"] else None
    return Job(
        id=f"{row['id'][:8]}-0-{STEP}-{uuid.uuid4().hex[:6]}",
        kind="score",
        gpu=MACHINE,
        **catalogue.USUAL_MACHINE,
        max_seconds=JUDGE_CHECK_MAX_SECONDS if row["work"] == READ else JUDGE_AGAIN_MAX_SECONDS,
        download_gb=0.0,
        spec={
            "server": llama.binary() if real else "",
            "base_gguf": str(paths.base_gguf(model.id, model.revision)) if model else "",
            "trained_gguf": "",
            "judge": str(measure.require_judge(project.judge)) if real else "",
            "judge_question": "",
            "form": project.form.name,
            "parts": str(paths.parts),
            "projects": str(paths.holding(project.id)),
            "project": project.id,
            "sampling": project.answer,
            "tasks": tasks,
            "general": {"rows": [], "shown": [], "keys": {"original": "", "trained": ""}, "subjects": []},
            "skill": 0.0,
        },
    )


def _start(
    connection: sqlite3.Connection, trainer: Trainer, row: dict, job: Job, entries: list[dict]
) -> dict | None:
    """Nothing when another job still holds the Mac. The check then keeps its place."""
    try:
        ledger.reserve_gpu(
            connection,
            account=trainer.account(job),
            job_id=job.id,
            pipeline_id=row["id"],
            loop=0,
            step=STEP,
            worst_usd=0.0,
        )
    except Refused:
        return None
    held = {"job": {**asdict(job), "spec": {}}, "call_id": None, "entries": entries}
    _set(connection, row["id"], state="running", job=held, reason="")
    held["call_id"] = trainer.submit(job)
    _set(connection, row["id"], job=held)
    return held


def work_one(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project, asked) -> None:
    """Runs one reading to its end, or takes back the one that a closed studio left running."""
    row = _row(connection, project)
    assert row is not None and row["id"] == asked[0], "a use case has one check at a time"
    if row["state"] == "running":
        held = json.loads(row["job"]) if row["job"] else None
    else:
        refusal = _not_now(trainer, project)
        if refusal:
            return _ended(connection, row, refusal)
        if row["work"] == SCORE:
            tasks, entries = again.tasks(connection, paths, _target(paths, row, project)), []
        else:
            tasks, entries = _reading_tasks(connection, trainer, row, project)
        job = None
        try:
            job = _make_job(paths, trainer, project, row, tasks)
            held = _start(connection, trainer, row, job, entries)
        except (OSError, StudioError, StepFailed, ConnectionLost) as error:
            if job is not None:
                gpu_job.stop(connection, trainer, job, None)
            return _ended(connection, row, f"It could not start: {error}")
        if held is None:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            return None
    if held is None or held["call_id"] is None:
        if held is not None:
            gpu_job.stop(connection, trainer, gpu_job.stored(held["job"]), None)
        return _ended(connection, row, "The studio closed while it was starting.")
    result, reason = _follow(connection, trainer, row, held)
    if result is None:
        return _ended(connection, row, reason)
    return _finish(connection, paths, trainer, project, row, held["entries"], result)


def _follow(connection, trainer: Trainer, row: dict, held: dict) -> tuple[dict | None, str]:
    """The job ends itself at its time limit, so this wait ends too."""
    job, call_id = gpu_job.stored(held["job"]), held["call_id"]
    cursor, checked = 0, time.monotonic()
    while True:
        why = ""
        asked = connection.execute(
            "SELECT stop_requested FROM judge_checks WHERE id = ?", (row["id"],)
        ).fetchone()
        if asked["stop_requested"]:
            why = "You stopped it."
        elif time.monotonic() - checked > BATTERY_CHECK_SECONDS:
            checked, why = time.monotonic(), trainer.interruption(job)
        if why:
            confirmed = gpu_job.stop(connection, trainer, job, call_id)
            return None, why if confirmed else f"{why} {gpu_job.not_confirmed(job)}"
        try:
            update = trainer.poll(job, call_id, cursor)
        except ConnectionLost:
            time.sleep(gpu_job.POLL_ERROR_BACKOFF_SECONDS)
            continue
        cursor = update.cursor
        phases = [event["name"] for event in update.events if event["type"] == "phase"]
        if phases:
            _set(connection, row["id"], phase=phases[-1])
        if update.state in FINAL_STATES:
            ledger.settle(connection, job.id, spent_usd=0.0, note=update.state)
            if update.state == "succeeded":
                return update.result, ""
            if update.state == "cancelled":
                return None, update.reason or "You stopped it."
            return None, f"The job failed: {update.error}"
        time.sleep(gpu_job.POLL_SECONDS)


def _finish(
    connection, paths, trainer, project: Project, row: dict, entries: list[dict], result: dict
) -> None:
    measured = {entry["key"]: entry for entry in result["measured"]}
    if row["work"] == SCORE:
        target = _target(paths, row, project)
        judge = "a simulated judge" if trainer.name == "fake" else measure.reader_name(target)
        earlier = (*project.earlier, {"rules": project.rules, "scores": _scores(connection, paths, project)})
        with transaction(connection):
            again.move(connection, paths, target, measured, judge)
            fields = {"state": "used" if row["pool"] else "dropped", "phase": "", "reason": "", "job": None}
            _set(connection, row["id"], **fields, ended_at=now())
            _save(
                paths,
                project,
                replace(judging.load(_folder(paths, project)), rules=target.rules, earlier=earlier),
            )
        return
    names = ("again",) if row["wanted"]["again"] else (*MODEL_SET_UPS, "given")
    answers = [reply for name in names for reply in measured[name]["answers"]]
    broken = [found for name in names for found in measured[name]["read"]]
    pool = [
        {**entry, **{name: reply[name] for name in ("answer", "finished")}, "broken": found}
        for entry, reply, found in zip(entries, answers, broken, strict=True)
    ]
    if row["wanted"]["again"]:
        rounds = {**row["rounds"], "again": True, NEW: []}
    else:
        pool = [entry for entry in pool if entry["finished"] and entry["answer"].strip()]
        seen = _shown_before(connection, project)
        taken = {index for index, entry in enumerate(pool) if normalise(entry["question"]) in seen}
        cards = _deal(pool, JUDGE_CARDS, taken, row["id"])
        shown = [*sorted(taken), *cards]
        rounds = {FIRST: cards, NEW: [], "again": False, "given": {}, "shown": shown}
        if not cards:
            passed = sum(map(_passes, pool))
            return _ended(
                connection,
                row,
                f"{passed} of the {len(pool)} answers passed. A check needs {JUDGE_CARDS // 2} that pass and "
                f"{JUDGE_CARDS // 2} that don't, on different messages that you haven't seen. Make a "
                "rule clearer, then try again.",
            )
    spent = sum(measured[name]["judged_seconds"] for name in names)
    seconds = round(spent / len(answers), 3) if spent else row["seconds"]
    fields = {"state": "open", "rules": row["wanted"]["rules"], "pool": pool, "rounds": rounds, "phase": ""}
    _record(paths, project, {**row, **fields, "seconds": seconds})
    _set(connection, row["id"], **fields, seconds=seconds, job=None, reason="", ended_at=now())


def _scores(connection: sqlite3.Connection, paths: Paths, project: Project) -> list[tuple[str, float]]:
    """The last version and the best prompt, before their rules change."""
    lines = library.benchmark(connection, paths, project)["lines"]
    test, metric = project.main_test, project.main_metric
    last = next(line for line in lines if line["kind"] == measure.TRAINED and test in line["tests"])
    prompts = [
        line["tests"][test]["metrics"][metric]
        for line in lines
        if line["kind"] in measure.BASELINES and line["model"] == last["model"] and test in line["tests"]
    ]
    own = (last["label"].lower(), last["tests"][test]["metrics"][metric])
    return [own, *([("the best prompt", max(prompts))] if prompts else [])]


# What the page reads


def _card(row: dict) -> dict | None:
    rounds = row["rounds"]
    left = _left(rounds)
    if not left:
        return None
    cards, entry = rounds[_now(rounds)], row["pool"][left[0]]
    return {
        "id": left[0],
        "number": len(cards) - len(left) + 1,
        "of": len(cards),
        "question": entry["question"],
        **before(entry),
        "answer": entry["answer"],
        "right": "" if normalise(entry["right"]) == normalise(entry["answer"]) else entry["right"],
    }


def _stage(row: dict | None) -> str:
    if row is None or row["state"] in ("stopped", "used"):
        return "rules"
    if row["state"] in BUSY:
        return "scoring" if row["work"] == SCORE else "reading"
    if _left(row["rounds"]):
        return "check"
    return "result"


def _chosen(row: dict) -> dict:
    pool, rounds = row["pool"], row["rounds"]
    cards = rounds[_now(rounds)]
    return {
        "read": len(pool),
        "passed": sum(map(_passes, pool)),
        "model": catalogue.model(row["model"]).name if row["model"] else "",
        "by_model": sum(pool[index]["by"] != DATA for index in cards),
        "by_data": sum(pool[index]["by"] == DATA for index in cards),
    }


def _samples(connection: sqlite3.Connection, trainer: Trainer, project: Project) -> list[dict]:
    rows = _messages(connection, trainer, project, set())
    every = max(1, len(rows) // SAMPLES)
    return [{"question": row["question"], "right": row["answer"]} for row in rows[::every][:SAMPLES]]


def read(connection: sqlite3.Connection, paths: Paths, trainer: Trainer, project: Project) -> dict:
    if not project.ruled:
        raise StudioError("Code scores this use case, so it has no judge to check")
    row, stage = _row(connection, project), "rules"
    stage = _stage(row)
    held, shown = row is not None and bool(row["pool"]), row or {}
    typed = stage in ("reading", "scoring") or shown.get("state") == "stopped"
    wanted = shown["wanted"]["rules"] if typed else None
    file = measure.judge_file(project.judge)
    here = trainer.name == "fake" or file.is_file()
    return {
        "stage": stage,
        "in_use": {"rules": project.rules, "check": project.check, "refusal": project.judge_refusal},
        "rules": wanted or (shown["rules"] if held else None) or project.rules,
        "most_rules": JUDGE_RULES,
        "refused": [verdict["rules"] for verdict in project.verdicts if not verdict["ok"]],
        "passed": [verdict["rules"] for verdict in project.verdicts if verdict["ok"]],
        "again": bool(held and shown["rounds"]["again"]),
        "fresh": bool(held and shown["rounds"][NEW]),
        "checked": bool(held and shown["rounds"]["given"]),
        "card": _card(shown) if stage == "check" else None,
        "result": _result(shown) if stage == "result" else None,
        "chosen": _chosen(shown) if stage == "result" else None,
        "phase": shown.get("phase", ""),
        "reason": shown.get("reason", ""),
        "seconds": shown.get("seconds") or (project.check or {}).get("seconds"),
        "cannot": _cannot(connection, paths, trainer, project),
        "versions": again.scored(connection, project),
        "samples": _samples(connection, trainer, project),
        "judge": {
            "name": project.judge.name,
            "here": here,
            "gb": judging.FILE_GB,
            "free_gb": round(shutil.disk_usage(paths.home).free / 1e9),
            "command": f"uvx hf download {project.judge.repository} {project.judge.file} "
            f"--revision {project.judge.revision}",
        },
    }
