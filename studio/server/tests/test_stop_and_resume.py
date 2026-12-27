from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from contextlib import contextmanager

import pytest
from conftest import MODEL, PROJECTS, wait_until
from studio.db import session
from studio.errors import Refused, StepFailed, StudioError
from studio.limits import MAX_FAILURES_PER_STEP, MAX_RESUMES_PER_STEP
from studio.process import signal_group
from studio.trainer import Job
from studio.trainer.local import KILLED, alive

from studio import catalogue, engine, gpu_job, ledger, other_prompts


def gpu_process(studio, pipeline_id: str, step: str = "train") -> int | None:
    row = studio.connection.execute(
        "SELECT job FROM steps WHERE pipeline_id = ? AND name = ?", (pipeline_id, step)
    ).fetchone()
    call = json.loads(row["job"])["call_id"] if row["job"] else None
    return int(call.removeprefix("fake-")) if call else None


def in_background(studio, pipeline_id: str) -> threading.Thread:
    def work() -> None:
        with session(studio.paths.database) as connection:
            engine.advance(connection, studio.paths, studio.trainer, pipeline_id, lambda _: None)

    thread = threading.Thread(target=work)
    thread.start()
    return thread


def events(studio, pipeline_id: str, kind: str, step: str = "train") -> list[dict]:
    rows = studio.connection.execute(
        "SELECT payload FROM events WHERE pipeline_id = ? AND type = ? AND step = ? ORDER BY seq",
        (pipeline_id, kind, step),
    )
    return [json.loads(row["payload"]) for row in rows]


def test_stop_kills_the_machine_and_settles_what_it_cost(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    pipeline_id = studio.to_training()
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: events(studio, pipeline_id, "metric"))
    process = gpu_process(studio, pipeline_id)
    assert alive(process)
    result = engine.stop(studio.connection, studio.trainer, pipeline_id)
    assert result["gpu_off"]
    assert not alive(process)
    thread.join(timeout=10)
    assert studio.pipeline(pipeline_id)["status"] == "stopped"
    entry = studio.ledger()[0]
    assert entry["state"] == "settled"
    assert 0 < entry["spent_usd"] < entry["reserved_usd"]


def test_a_stop_that_cannot_be_confirmed_says_so_and_blocks_new_spending(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "20")
    monkeypatch.setattr("studio.trainer.local.STOP_CONFIRM_SECONDS", 0.05)
    monkeypatch.setenv("STUDIO_FAKE_FAULT", "unstoppable")
    pipeline_id = studio.to_training(examples=600)
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: events(studio, pipeline_id, "metric"))
    process = gpu_process(studio, pipeline_id)
    result = engine.stop(studio.connection, studio.trainer, pipeline_id)
    assert not result["gpu_off"]
    thread.join(timeout=10)
    assert studio.ledger()[0]["state"] == "unconfirmed"
    with pytest.raises(Refused, match="Could not confirm"):
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    os.killpg(process, signal.SIGKILL)
    wait_until(lambda: not alive(process))
    assert engine.stop(studio.connection, studio.trainer, pipeline_id)["gpu_off"]
    assert studio.ledger()[0]["state"] == "settled"


def test_a_failed_training_asks_for_the_price_again_and_keeps_earlier_steps(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_FAULT", "crash")
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "failed"
    assert "out of memory" in studio.pipeline(pipeline_id)["reason"]
    written = studio.step(pipeline_id, "write")
    monkeypatch.delenv("STUDIO_FAKE_FAULT")
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "waiting"
    assert studio.step(pipeline_id, "price")["status"] == "waiting"
    assert studio.step(pipeline_id, "write") == written
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"


def test_a_failure_after_a_paid_job_does_not_pay_for_it_again(studio, monkeypatch):
    pipeline_id = studio.to_training()
    original = gpu_job._download
    monkeypatch.setattr(gpu_job, "_download", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    assert studio.advance(pipeline_id) == "failed"
    paid = studio.ledger()
    assert [entry["step"] for entry in paid] == ["train"]
    monkeypatch.setattr(gpu_job, "_download", original)
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    again = studio.ledger()[:1]
    assert again[0]["spent_usd"] == pytest.approx(paid[0]["spent_usd"], abs=1e-6), (
        "only the download is added"
    )
    assert [{**entry, "spent_usd": 0} for entry in again] == [{**entry, "spent_usd": 0} for entry in paid]


def test_a_lost_connection_is_reported_and_no_event_is_lost_or_doubled(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    pipeline_id = studio.to_training()
    offline = studio.paths.home / "fake-gpu" / "offline"
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: events(studio, pipeline_id, "metric"))
    offline.touch()
    wait_until(lambda: events(studio, pipeline_id, "connection"))
    offline.unlink()
    thread.join(timeout=30)
    assert studio.pipeline(pipeline_id)["status"] == "done"
    assert [event["online"] for event in events(studio, pipeline_id, "connection")] == [False, True]
    steps = [event["step"] for event in events(studio, pipeline_id, "metric")]
    assert steps == list(range(1, len(steps) + 1))


def test_a_killed_studio_finds_its_training_again(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "25")
    pipeline_id = studio.to_training(examples=300)
    environment = {
        **os.environ,
        "STUDIO_HOME": str(studio.paths.home.parent),
        "STUDIO_PROJECTS": str(PROJECTS),
    }
    runner = subprocess.Popen(
        [sys.executable, "-m", "studio.cli", "--simulate", "continue", pipeline_id],
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )
    try:
        wait_until(lambda: events(studio, pipeline_id, "metric"), seconds=20)
        process = gpu_process(studio, pipeline_id)
    finally:
        runner.kill()
        runner.wait()
    assert studio.pipeline(pipeline_id)["status"] == "running"
    assert studio.advance(pipeline_id) == "done", studio.pipeline(pipeline_id)["reason"]
    assert gpu_process(studio, pipeline_id) == process
    assert len([entry for entry in studio.ledger() if entry["step"] == "train"]) == 1
    steps = [event["step"] for event in events(studio, pipeline_id, "metric")]
    assert steps == list(range(1, len(steps) + 1))


def test_a_studio_that_dies_while_starting_a_job_knows_no_gpu_can_run(studio, monkeypatch):
    pipeline_id = studio.to_training()

    class Died(BaseException):
        pass

    def die(_):
        raise Died

    submit = studio.trainer.submit
    monkeypatch.setattr(studio.trainer, "submit", die)
    with pytest.raises(Died):
        studio.advance(pipeline_id)
    assert studio.ledger()[0]["state"] == "open"
    monkeypatch.setattr(studio.trainer, "submit", submit)
    assert studio.advance(pipeline_id) == "stopped"
    assert studio.pipeline(pipeline_id)["reason"] == gpu_job.NEVER_ARRIVED
    assert studio.ledger()[0]["state"] == "settled"


def test_a_cancelled_job_never_starts_afterwards(studio):
    job = Job(
        id="late",
        kind="export",
        gpu="mac",
        **catalogue.USUAL_MACHINE,
        max_seconds=60,
        download_gb=0.0,
        spec={},
    )
    assert studio.trainer.cancel(job, None)
    folder = studio.paths.home / "fake-gpu" / "late"
    done = subprocess.run(
        [sys.executable, "-m", "studio.trainer.fake_gpu", str(folder)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "cancelled before it started" in done.stderr
    assert not (folder / "events.jsonl").exists()


def test_the_reason_is_the_error_of_the_job_and_never_one_of_its_warnings(studio):
    folder = studio.paths.home / "fake-gpu" / "ended"
    folder.mkdir(parents=True)
    output = folder / "output.txt"
    output.write_text("tracker.py:279: UserWarning: leaked objects\n  warnings.warn('leaked objects')\n")
    assert studio.trainer._error(folder) == KILLED
    output.write_text("Traceback (most recent call last)\n  line 1\nRuntimeError: no space left\n")
    assert studio.trainer._error(folder) == "RuntimeError: no space left"


def _resume(studio, pipeline_id: str) -> None:
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    if studio.step(pipeline_id, "price")["status"] == "todo":
        assert studio.advance(pipeline_id) == "waiting"
        studio.approve_price(pipeline_id)


def _pause_to_charge(studio, monkeypatch, pipeline_id: str) -> None:
    with monkeypatch.context() as low:
        low.setattr("studio.gpu_job.BATTERY_CHECK_SECONDS", 0)
        low.setattr(studio.trainer, "interruption", lambda _: "The battery fell to 15%.")
        assert studio.advance(pipeline_id) == "stopped"


def _stop_by_the_person(studio, monkeypatch, pipeline_id: str) -> None:
    seen = len(events(studio, pipeline_id, "metric"))
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: len(events(studio, pipeline_id, "metric")) > seen)
    assert engine.stop(studio.connection, studio.trainer, pipeline_id)["gpu_off"]
    thread.join(timeout=10)


def _restart_the_mac(studio, monkeypatch, pipeline_id: str) -> None:
    seen = len(events(studio, pipeline_id, "metric"))
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: len(events(studio, pipeline_id, "metric")) > seen)
    with monkeypatch.context() as off:
        off.setattr("studio.trainer.local.boot", lambda: "another start of this Mac")
        thread.join(timeout=10)
    os.killpg(gpu_process(studio, pipeline_id), signal.SIGKILL)
    assert "This Mac restarted" in studio.pipeline(pipeline_id)["reason"]


def _close_while_it_starts(studio, monkeypatch, pipeline_id: str) -> None:
    class Died(BaseException):
        pass

    def die(job):
        raise Died

    with monkeypatch.context() as closing:
        closing.setattr(studio.trainer, "submit", die)
        with pytest.raises(Died):
            studio.advance(pipeline_id)
    assert studio.advance(pipeline_id) == "stopped"


@pytest.mark.parametrize(
    "pause", [_pause_to_charge, _stop_by_the_person, _restart_the_mac, _close_while_it_starts]
)
def test_five_pauses_and_one_real_failure_leave_the_training_free_to_finish(studio, monkeypatch, pause):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    pipeline_id = studio.to_training()
    for _ in range(5):
        pause(studio, monkeypatch, pipeline_id)
        assert studio.pipeline(pipeline_id)["status"] == "stopped"
        _resume(studio, pipeline_id)
    with monkeypatch.context() as broken:
        broken.setenv("STUDIO_FAKE_FAULT", "crash")
        assert studio.advance(pipeline_id) == "failed"
    assert engine._tries(studio.connection, pipeline_id, 1, "train") == (1, 5)
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "2000")
    _resume(studio, pipeline_id)
    assert studio.advance(pipeline_id) == "done"


def test_a_training_is_resumed_a_bounded_number_of_times(studio, monkeypatch):
    monkeypatch.setattr(engine, "MAX_RESUMES_PER_STEP", 2)
    pipeline_id = studio.to_training()
    for _ in range(2):
        _close_while_it_starts(studio, monkeypatch, pipeline_id)
        _resume(studio, pipeline_id)
    _close_while_it_starts(studio, monkeypatch, pipeline_id)
    with pytest.raises(Refused, match="resumed 2 times, the most allowed"):
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)


def test_a_restart_of_the_mac_never_signals_a_program_that_took_the_same_number(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    pipeline_id = studio.to_training()
    thread = in_background(studio, pipeline_id)
    wait_until(lambda: events(studio, pipeline_id, "metric"))
    process = gpu_process(studio, pipeline_id)
    job = gpu_job.stored(
        json.loads(studio.connection.execute("SELECT job FROM steps WHERE name = 'train'").fetchone()[0])[
            "job"
        ]
    )
    with monkeypatch.context() as off:
        off.setattr("studio.trainer.local.boot", lambda: "another start of this Mac")
        assert studio.trainer.cancel(job, f"fake-{process}")
        assert alive(process)
    assert engine.stop(studio.connection, studio.trainer, pipeline_id)["gpu_off"]
    thread.join(timeout=10)


def test_a_job_that_gives_up_on_a_low_battery_says_why_and_did_not_fail(studio):
    job = Job(
        id="tired",
        kind="score",
        gpu="mac",
        **catalogue.USUAL_MACHINE,
        max_seconds=60,
        download_gb=0.0,
        spec={},
    )
    folder = studio.trainer.folder(job)
    folder.mkdir(parents=True)
    (folder / "output.txt").write_text("")
    (folder / "job.json").write_text(json.dumps({"spec": {}, "max_seconds": 60}))
    code = (
        "from studio.errors import Stopped; from studio.trainer.answering import run\n"
        "def work(*_, **__): raise Stopped('The battery stayed too low.')\n"
        "run(work)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(folder)], capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 0, done.stderr
    update = studio.trainer.poll(job, "fake-999999", 0)
    assert (update.state, update.reason) == ("cancelled", "The battery stayed too low.")


def test_a_step_that_keeps_failing_is_not_tried_for_ever(studio, monkeypatch):
    pipeline_id = studio.to_training()
    monkeypatch.setattr(gpu_job, "_download", lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    for _ in range(2):
        assert studio.advance(pipeline_id) == "failed"
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "failed"
    with pytest.raises(Refused, match="failed 3 times"):
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)


def test_only_one_process_runs_steps(studio):
    with engine.worker_lock(studio.paths) as first, engine.worker_lock(studio.paths) as second:
        assert first and not second


def test_loops_reuse_the_baselines_and_carry_the_proposal(studio):
    pipeline_id = studio.to_training(loops=2)
    assert studio.advance(pipeline_id) == "waiting"
    proposal = studio.step(pipeline_id, "propose", loop=1)["outputs"]
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    assert studio.step(pipeline_id, "price")["outputs"]["settings"] == proposal["settings"]
    studio.approve_price(pipeline_id)
    assert studio.advance(pipeline_id) == "done"
    assert studio.step(pipeline_id, "score", loop=2)["inputs"]["measured"] == ["trained"]
    assert len(studio.step(pipeline_id, "compare", loop=2)["outputs"]["loops"]) == 2


def test_baselines_are_measured_again_when_the_set_up_changes(studio):
    first = studio.to_training()
    assert studio.advance(first) == "done"
    studio.score_every_prompt()
    for changed, measured in (("prompt", ["prompt", "trained"]), ("examples", ["trained"])):
        studio.connection.execute("UPDATE measurements SET key = key || '-old' WHERE variant = ?", (changed,))
        second = studio.to_training()
        assert studio.advance(second) == "done"
        assert studio.step(second, "score")["inputs"]["measured"] == measured
    assert other_prompts.left(studio.connection, studio.project, MODEL) == ["examples"]
    studio.score_every_prompt()
    assert other_prompts.left(studio.connection, studio.project, MODEL) == []


def test_a_low_battery_stops_the_job_and_the_run_can_resume(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "60")
    monkeypatch.setattr("studio.gpu_job.BATTERY_CHECK_SECONDS", 0)
    pipeline_id = studio.to_training()
    monkeypatch.setattr(studio.trainer, "interruption", lambda _: "The battery fell to 15%.")
    assert studio.advance(pipeline_id) == "stopped"
    wait_until(lambda: not alive(gpu_process(studio, pipeline_id)))
    assert "15%" in studio.step(pipeline_id, "train")["error"]
    monkeypatch.setattr(studio.trainer, "interruption", lambda _: "")
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert studio.pipeline(pipeline_id)["status"] == "running"


def test_a_machine_that_is_just_exiting_still_counts_as_stopped(monkeypatch):
    def refused(pid, number):
        raise PermissionError(1, "Operation not permitted")

    exiting = subprocess.Popen(["/usr/bin/true"], start_new_session=True)
    monkeypatch.setattr(os, "killpg", refused)
    signal_group(exiting.pid, signal.SIGKILL)
    wait_until(lambda: not alive(exiting.pid))


def test_a_full_disk_pauses_the_worker_and_does_not_end_it(studio, monkeypatch):
    pipeline_id = studio.create()
    monkeypatch.setattr(engine, "TROUBLE_SECONDS", 0.01)
    monkeypatch.setattr(engine, "LOCK_RETRY_SECONDS", 0.01)
    real, health, quit_event, seen = engine.session, engine.Health(), threading.Event(), []

    @contextmanager
    def full_twice(path):
        seen.append(health.trouble)
        if len(seen) <= 2:
            raise sqlite3.OperationalError("unable to open database file")
        with real(path) as connection:
            yield connection

    monkeypatch.setattr(engine, "session", full_twice)
    worker = threading.Thread(
        target=engine.work, args=(studio.paths, studio.trainer, quit_event, health), daemon=True
    )
    worker.start()
    wait_until(lambda: studio.pipeline(pipeline_id)["status"] != "running")
    quit_event.set()
    worker.join(5)
    assert "can't save its work" in seen[1], "the page says what is wrong while it lasts"
    assert health.trouble == ""


def test_a_damaged_use_case_says_so_and_the_worker_goes_on_once_it_is_repaired(studio, monkeypatch):
    monkeypatch.setattr(engine, "TROUBLE_SECONDS", 0.01)
    real, seen = engine._work_once, []

    def damaged_twice(paths, trainer):
        seen.append(health.trouble)
        if len(seen) <= 2:
            raise StudioError("The file test.jsonl is damaged")
        real(paths, trainer)

    monkeypatch.setattr(engine, "_work_once", damaged_twice)
    pipeline_id = studio.create()
    health, leave = engine.Health(), threading.Event()
    worker = threading.Thread(
        target=engine.work, args=(studio.paths, studio.trainer, leave, health), daemon=True
    )
    worker.start()
    wait_until(lambda: studio.pipeline(pipeline_id)["status"] != "running")
    leave.set()
    worker.join(5)
    assert "test.jsonl is damaged" in seen[1], "the page names the file"
    assert health.trouble == ""


def test_a_job_turned_away_before_it_was_sent_never_locks_the_run(studio, monkeypatch):
    pipeline_id = studio.to_training()

    def turned_away(_):
        raise StepFailed("Another copy of the studio has a training at Modal")

    with monkeypatch.context() as patched:
        patched.setattr(studio.trainer, "submit", turned_away)
        for _ in range(MAX_FAILURES_PER_STEP + 1):
            assert studio.advance(pipeline_id) == "failed"
            engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    assert ledger.loop_spent(studio.connection, pipeline_id, 1, ledger.GPU_ACCOUNTS) == 0
    assert studio.advance(pipeline_id) == "done"


def test_a_job_that_is_turned_away_for_ever_still_ends(studio, monkeypatch):
    pipeline_id = studio.to_training()

    def turned_away(_):
        raise StepFailed("Another copy of the studio has a training at Modal")

    monkeypatch.setattr(studio.trainer, "submit", turned_away)
    for _ in range(MAX_RESUMES_PER_STEP):
        assert studio.advance(pipeline_id) == "failed"
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    studio.advance(pipeline_id)
    with pytest.raises(Refused, match=f"resumed {MAX_RESUMES_PER_STEP} times"):
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
