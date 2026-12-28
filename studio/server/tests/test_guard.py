"""Each scene plays the studio, the guard and the job against a stand-in for Modal, and holds the rules."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import modal.exception as errors
import pytest
from modal_world import (
    FOREVER,
    HOUR,
    JOB,
    OFFLINE,
    RESULT_KEPT,
    Outcome,
    Scene,
    Training,
    Watcher,
    World,
    play,
)
from studio.limits import (
    GUARD_LATE_SECONDS,
    SCALEDOWN_SECONDS,
    STARTUP_MAX_SECONDS,
    life_seconds,
    most_paid_seconds,
)
from studio.trainer import modal_gpu
from studio_gpu import guard

from studio import catalogue, gpu_job, ledger

DAY = 24 * HOUR
CRASHES = Training(crashes=True)
LONG = Training(work=1500)
RANDOM_SCENES = 200
SETTLED, UNCONFIRMED = "settled", "unconfirmed"
BAD = ValueError("bad")


def down(host: str, start: float, end: float, *, only: tuple[str, ...] = ()):
    """No network for this host between two moments."""

    def fault(where: str, what: str, at: float):
        cut = where == host and start <= at < end and not what.startswith("sent ")
        return OFFLINE if cut and (not only or what in only) else None

    return fault


def once(what: str, error: Exception, *, host: str = "mac", after: float = 0):
    left = [error]

    def fault(where: str, asked: str, at: float):
        return left.pop() if left and where == host and asked == what and at > after else None

    return fault


def both(*faults):
    return lambda *asked: next((error for fault in faults if (error := fault(*asked)) is not None), None)


def broken_rules(scene: Scene, seen: Outcome, *, healthy: bool = False) -> list[str]:
    """`healthy` says that nothing in the scene gives a reason to stop the training."""
    opened_again = any(at > scene.dies_at or scene.dies_on for at in scene.opens_at)
    studio_open = opened_again or (scene.dies_at == FOREVER and not scene.dies_on)
    stopped = scene.stops_at < FOREVER
    found = []
    if seen.cost > gpu_job.worst_usd(JOB):
        found.append("it cost more than the highest price")
    if seen.sent > 1 or seen.finished > 1:
        found.append("the training was sent twice")
    if seen.ended and seen.entry["state"] == "open":
        found.append("the run ended with an open reservation")
    if seen.ended and seen.entry["state"] == SETTLED and seen.outlived:
        found.append("the studio settled a training that is still at Modal")
    if seen.ended and seen.entry["state"] == SETTLED:
        spent = seen.entry["spent_usd"]
        if spent + 0.002 < seen.paid_seconds * catalogue.gpu(JOB.gpu).usd_per_second:
            found.append("the studio counted less than it cost")
    if studio_open and not seen.ended:
        found.append("the studio still waits")
    if seen.finished and studio_open and not stopped and seen.ended != "ok":
        found.append("a finished training was lost")
    if healthy and not stopped and seen.finished != 1:
        found.append("a healthy training was stopped")
    return found


@pytest.fixture
def played(monkeypatch, tmp_path):
    def run(scene: Scene, *, healthy: bool = False, after=None) -> Outcome:
        seen = play(scene, monkeypatch, tmp_path, after=after)
        assert broken_rules(scene, seen, healthy=healthy) == [], seen
        return seen

    return run


def told(seen: Outcome) -> tuple[str, str] | None:
    found = seen.store.get(guard.guard_key(JOB.id))
    return None if found is None else (found["why"], found["state"])


CRASH_ENDED = (guard.NEVER_BEGAN, guard.STOPPING)
TOO_LONG = (guard.TOO_LONG, guard.STOPPED)


class TestTheStudioOnlySendsTheGuard:
    @pytest.mark.parametrize("error", [errors.NotFoundError("no guard"), RuntimeError("odd")])
    def test_a_guard_that_is_refused_means_that_nothing_was_sent(self, played, error):
        seen = played(Scene(faults=once("send guard", error)))
        assert (seen.sent, seen.entry["state"], seen.entry["spent_usd"]) == (0, SETTLED, 0)
        assert "could not start" in seen.error

    @pytest.mark.parametrize("seconds", [0.5, 2, 300])
    def test_a_guard_that_never_arrived_costs_nothing(self, played, seconds):
        dropped = [FOREVER]

        def fault(host, what, at):
            if host == "mac" and what == "send guard":
                dropped[0] = min(dropped[0], at)
            return OFFLINE if host == "mac" and dropped[0] <= at < dropped[0] + seconds else None

        seen = played(Scene(faults=fault))
        assert (seen.sent, seen.entry["spent_usd"]) == (0, 0)
        assert seen.error == gpu_job.NEVER_ARRIVED

    @pytest.mark.parametrize("dies_on", ["send guard", "sent guard"])
    @pytest.mark.parametrize("opens_at", [(), (HOUR,)])
    @pytest.mark.parametrize("training", [Training(), CRASHES])
    def test_a_mac_that_goes_off_while_sending(self, played, dies_on, opens_at, training):
        arrived = dies_on == "sent guard"
        scene = Scene(training=training, dies_on=dies_on, opens_at=opens_at)
        seen = played(scene, healthy=arrived and not training.crashes)
        assert seen.sent == int(arrived)

    def test_a_guard_whose_answer_was_lost_is_found_again(self, played):
        seen = played(Scene(faults=once("sent guard", OFFLINE)), healthy=True)
        assert seen.ended == "ok"

    def test_a_job_that_arrived_before_the_mac_died_is_followed_on_reopening(self, played):
        seen = played(Scene(dies_on="sent guard", opens_at=(HOUR,)), healthy=True)
        assert (seen.ended, seen.result["steps"]) == ("ok", 1)


class TestTheGuardSendsTheTrainingOnce:
    def test_a_lost_answer_is_found_by_the_claim_of_the_training(self, played):
        lost = once("sent train", OFFLINE, host="modal")
        assert played(Scene(faults=lost), healthy=True).ended == "ok"

    def test_a_lost_answer_of_a_training_that_never_begins_stops_the_app(self, played):
        """Nobody knows its name, so nothing smaller can end it."""
        seen = played(Scene(training=CRASHES, faults=once("sent train", OFFLINE, host="modal")))
        assert told(seen) == (guard.NEVER_BEGAN, guard.STOPPING)
        assert modal_gpu.NEVER_BEGAN in seen.error, "the studio asked Modal that nothing runs"
        assert seen.paid_seconds <= STARTUP_MAX_SECONDS + GUARD_LATE_SECONDS

    @pytest.mark.parametrize("moved_at", [3, 5.25, 5.3, 5.35, 5.4, 5.45, 5.5, 5.6])
    def test_a_guard_that_is_moved_while_it_sends_never_sends_twice(self, played, moved_at):
        played(Scene(training=LONG, guard=Watcher(moved_at=(moved_at,))))

    @pytest.mark.parametrize("moved_at", [8, 30, 300, 599, 601, 640, 1200])
    def test_once_the_training_is_sent_a_move_changes_nothing(self, played, moved_at):
        played(Scene(training=LONG, guard=Watcher(moved_at=(moved_at,))), healthy=True)

    def test_a_guard_that_starts_again_after_the_clean_up_sends_nothing(self, played):
        """The studio deletes what a finished job left at Modal, and a guard can be moved at that moment."""

        def start_the_guard_again(world, connection, trainer):
            trainer.release(JOB)
            sent = next(call.sent for call in world.calls.values() if call.name == "guard")
            world.clock.spawn(lambda: guard.run(sent), host="modal", call="fc-again")
            world.clock.wait(HOUR)

        seen = played(Scene(), healthy=True, after=start_the_guard_again)
        assert seen.sent == 1

    @pytest.mark.parametrize("stops_at", [0.3, 5.2, 5.3, 5.4, 5.5, 6, 12])
    def test_a_stop_while_the_guard_sends_is_seen_by_one_of_them(self, played, stops_at):
        seen = played(Scene(training=LONG, stops_at=stops_at))
        assert (seen.ended, seen.entry["state"], seen.left_running) == ("Stopped", SETTLED, 0)

    @pytest.mark.parametrize("slow", ["put", "get", "send train", "cancel"])
    @pytest.mark.parametrize("stops_at", [5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 12, 14])
    @pytest.mark.parametrize("training", [LONG, CRASHES])
    def test_a_stop_while_the_line_of_the_guard_is_slow(self, played, slow, stops_at, training):
        def seconds(host, what):
            return 2 if host == "modal" and what == slow else 0.05

        seen = played(Scene(training=training, stops_at=stops_at, slow=seconds))
        assert (seen.ended, seen.entry["state"]) == ("Stopped", SETTLED)

    def test_the_studio_waits_until_the_app_is_really_stopped(self, played):
        lost = once("sent train", OFFLINE, host="modal")
        refused = down("modal", 0, 1500, only=("stop app",))
        seen = played(Scene(training=Training(crashes=True, startup=1), faults=both(lost, refused)))
        assert modal_gpu.NEVER_BEGAN in seen.error


class TestTheHighestPriceHolds:
    @pytest.mark.parametrize("dies_at", [FOREVER, 30])
    def test_a_start_that_crashes_every_time(self, played, dies_at):
        seen = played(Scene(training=CRASHES, dies_at=dies_at))
        assert told(seen) == CRASH_ENDED
        assert seen.paid_seconds <= STARTUP_MAX_SECONDS + GUARD_LATE_SECONDS

    @pytest.mark.parametrize(
        "scene", [Scene(training=CRASHES, dies_at=30), Scene(training=CRASHES, stops_at=60)]
    )
    def test_a_start_that_crashes_ends_its_own_app_and_no_other(self, played, scene, monkeypatch):
        """A cancel ends nothing there: on 27 December 2026 Modal took it and went on."""
        stopped = []
        monkeypatch.setattr(World, "ended", lambda world, app: stopped.append(app))
        seen = played(scene)
        assert (set(stopped), seen.left_running) == ({modal_gpu.own_app(JOB.id)}, 0)

    def test_the_guard_never_stops_an_app_that_can_hold_other_trainings(self):
        """Nothing is asked of Modal, so no stand-in is needed."""
        for shared in (modal_gpu.SHARED_APP, "neighbour", modal_gpu.own_app("other-job")):
            with pytest.raises(AssertionError, match="can hold other trainings"):
                guard._end_app(None, {"id": JOB.id + "-2", "app": shared})

    def test_a_guard_that_crashes_while_starting_ends_with_its_app(self, played, monkeypatch):
        stopped = []
        monkeypatch.setattr(World, "ended", lambda world, app: stopped.append(app))
        seen = played(Scene(guard=Watcher(crashes=True)))
        assert (seen.sent, seen.entry["state"]) == (0, SETTLED)
        assert modal_gpu.own_app(JOB.id) in stopped

    def test_a_machine_that_crashes_again_and_again_after_it_began(self, played):
        seen = played(Scene(training=Training(work=FOREVER, dies_after=3), dies_at=30))
        assert seen.paid_seconds <= most_paid_seconds(JOB.max_seconds)

    def test_a_training_that_never_ends(self, played):
        assert modal_gpu.TOO_LONG in played(Scene(training=Training(work=FOREVER))).error

    @pytest.mark.parametrize("moves", [(100, 300, 500, 595, 640), (2400,), (2411, 2413)])
    def test_a_guard_that_is_moved_keeps_the_same_end(self, played, moves):
        training = Training(work=FOREVER, dies_after=200)
        seen = played(Scene(training=training, guard=Watcher(moved_at=moves), dies_at=30))
        assert seen.left_running == 0

    @pytest.mark.parametrize("guarding", [Watcher(crashes=True), Watcher(queue=HOUR)])
    def test_a_guard_that_starts_late_or_never_sends_late_or_never(self, played, guarding):
        seen = played(Scene(training=CRASHES, guard=guarding, dies_at=30))
        assert seen.sent == int(not guarding.crashes)

    @pytest.mark.parametrize("start", [0, 3, 500, 1300])
    def test_a_guard_without_network_goes_on_when_it_is_back(self, played, start):
        faults = down("modal", start, start + 1200)
        seen = played(Scene(training=CRASHES, faults=faults, dies_at=30))
        assert seen.left_running == 0

    def test_a_guard_moved_while_it_has_no_network_still_ends_the_training(self, played):
        faults = down("modal", 480, 1700)
        seen = played(Scene(training=CRASHES, guard=Watcher(moved_at=(500,)), faults=faults, dies_at=30))
        assert (told(seen), seen.left_running) == (CRASH_ENDED, 0)

    @pytest.mark.parametrize("minutes", [3, 8, 30, 90])
    def test_a_cancel_that_modal_refuses_is_tried_until_it_works(self, played, minutes):
        """Each start that crashes is short, so the price holds for this long. Nothing else could stop it."""
        faults = down("modal", 0, STARTUP_MAX_SECONDS + 60 * minutes, only=("cancel",))
        training = Training(crashes=True, startup=5, again_after=60)
        assert told(played(Scene(training=training, faults=faults, dies_at=30))) == CRASH_ENDED

    def test_a_cancel_refused_for_hours_ends_the_attempts_and_the_studio_never_says_stopped(
        self, monkeypatch, tmp_path
    ):
        refused = down("modal", 0, FOREVER, only=("cancel",))
        faults = both(refused, down("mac", 0, FOREVER, only=("cancel",)))
        seen = play(Scene(training=CRASHES, faults=faults, horizon=9 * HOUR), monkeypatch, tmp_path)
        assert told(seen) == (guard.NEVER_BEGAN, guard.NOT_STOPPED)
        assert (seen.entry["state"], seen.left_running) == (UNCONFIRMED, 1)
        assert "Could not confirm that the GPU stopped" in seen.error
        assert any("has not stopped this job yet" in str(payload) for _, _, payload in seen.emitted)


class TestTheWaitForACard:
    @pytest.mark.parametrize("queue", [5, 299, 580])
    def test_a_card_that_comes_in_time_gives_the_training_all_its_time(self, played, queue):
        played(Scene(training=Training(queue=queue, work=1700)), healthy=True)

    @pytest.mark.parametrize("queue", [599, 601, 700])
    def test_a_card_that_comes_too_late_is_told_with_a_cost_marked_as_a_guess(self, played, queue):
        seen = played(Scene(training=Training(queue=queue)))
        assert modal_gpu.NEVER_BEGAN in seen.error and "an estimate" in seen.error
        assert seen.entry["note"] == ledger.ESTIMATE


class TestWhatTheStudioTells:
    def test_a_training_that_fails_keeps_its_reason(self, played):
        assert "ValueError: bad" in played(Scene(training=Training(raises=BAD))).error

    @pytest.mark.parametrize("training", [LONG, CRASHES])
    def test_a_stop_ends_the_machine(self, played, training):
        seen = played(Scene(training=training, stops_at=100))
        assert (seen.ended, seen.error, seen.entry["note"]) == (
            "Stopped",
            gpu_job.STOPPED["modal"],
            "stopped",
        )

    @pytest.mark.parametrize("minutes", [10, 20])
    def test_an_app_that_modal_was_slow_to_stop_is_counted_until_its_end(self, played, minutes):
        refused = down("modal", 0, STARTUP_MAX_SECONDS + minutes * 60, only=("look up app",))
        lost = once("sent train", OFFLINE, host="modal")
        always_up = Training(crashes=True, startup=50, again_after=1)
        seen = played(Scene(training=always_up, faults=both(lost, refused), sleeps=((30, HOUR),)))
        assert seen.paid_seconds > STARTUP_MAX_SECONDS + (minutes - 2) * 60, "its machine was up all along"

    def test_a_training_that_someone_stops_at_modal_is_not_told_as_a_stop_by_the_person(self, played):
        seen = played(Scene(training=Training(work=60, ends_with=errors.InputCancellation())))
        assert (seen.ended, seen.error) == ("Stopped", modal_gpu.STOPPED_THERE)

    def test_a_stop_by_the_person_is_told_as_theirs_even_when_modal_answers_first(self, played, monkeypatch):
        real = gpu_job._follow

        def answers_first(context, job, held):
            asked, context.should_stop = context.should_stop, lambda: False
            try:
                return real(context, job, held)
            finally:
                context.should_stop = asked

        monkeypatch.setattr(gpu_job, "_follow", answers_first)
        ended_there = Training(ends_with=errors.InputCancellation())
        assert played(Scene(training=ended_there, stops_at=1)).error == gpu_job.STOPPED["modal"]

    @pytest.mark.parametrize("asleep", [HOUR, 8 * HOUR, 6.9 * DAY])
    @pytest.mark.parametrize("training", [Training(), Training(raises=BAD), CRASHES])
    def test_a_mac_that_slept_past_the_end_learns_the_real_outcome_and_cost(self, played, asleep, training):
        scene = Scene(training=training, sleeps=((30, asleep),), horizon=9 * DAY)
        seen = played(scene, healthy=training == Training())
        begun = 315 if not training.crashes else STARTUP_MAX_SECONDS
        real = (begun + SCALEDOWN_SECONDS) * catalogue.usd_per_second(JOB)
        assert seen.entry["spent_usd"] == pytest.approx(real, rel=0.03)

    def test_a_result_that_modal_no_longer_has_is_not_counted_as_free(self, monkeypatch, tmp_path):
        scene = Scene(sleeps=((30, RESULT_KEPT + 8 * HOUR),), horizon=9 * DAY)
        seen = play(scene, monkeypatch, tmp_path)
        assert "no longer has the result" in seen.error
        assert seen.entry["spent_usd"] >= 312 * catalogue.usd_per_second(JOB)

    def test_a_connection_that_never_comes_back_settles_nothing(self, monkeypatch, tmp_path):
        monkeypatch.setattr(gpu_job, "POLL_ERROR_BACKOFF_SECONDS", 600.0)
        scene = Scene(faults=down("mac", 60, 8 * DAY), horizon=8 * DAY)
        seen = play(scene, monkeypatch, tmp_path)
        assert "could not be reached" in seen.error
        assert seen.entry["state"] == UNCONFIRMED
        assert [payload["online"] for _, kind, payload in seen.emitted if kind == "connection"] == [False]

    @pytest.mark.parametrize("off_by", [-900, -120, 900, 6 * HOUR])
    def test_a_wrong_clock_on_the_mac_changes_nothing(self, played, off_by):
        seen = played(Scene(clock_off_by=off_by), healthy=True)
        real = (315 + SCALEDOWN_SECONDS) * catalogue.usd_per_second(JOB)
        assert seen.entry["spent_usd"] == pytest.approx(real, rel=0.03)
        played(Scene(training=CRASHES, clock_off_by=off_by, dies_at=60))

    @pytest.mark.parametrize("what", ["result", "get"])
    @pytest.mark.parametrize(
        "error",
        [errors.AuthError("token"), errors.ResourceExhaustedError("rate"), errors.NotFoundError("gone")],
        ids=lambda error: type(error).__name__,
    )
    def test_an_odd_answer_from_modal_never_fails_a_healthy_training(self, played, what, error):
        assert played(Scene(faults=once(what, error, after=100)), healthy=True).ended == "ok"

    @pytest.mark.parametrize(
        "error",
        [
            ModuleNotFoundError("No module named grpclib"),
            FileNotFoundError("/adapters"),
            errors.InternalFailure("lost"),
            errors.AuthError("revoked"),
        ],
        ids=lambda error: type(error).__name__,
    )
    def test_an_error_of_the_machine_that_looks_like_the_network_still_ends_the_run(self, played, error):
        """Modal hands on the machine's own exception, with its own type."""
        seen = played(Scene(training=Training(ends_with=error)))
        assert (seen.ended, seen.entry["state"]) == ("StepFailed", SETTLED)


class TestAReservationThatCouldNotBeSettled:
    def ask_again(self, world, connection, trainer):
        assert connection.execute("SELECT state FROM ledger").fetchone()["state"] == UNCONFIRMED
        world.clock.wait(HOUR)
        gpu_job.clear_unconfirmed(connection, trainer)
        self.reason = connection.execute("SELECT error FROM steps").fetchone()["error"]

    def test_it_is_settled_once_modal_answers(self, played):
        """The person stopped it without network. The training went on, so its whole time is counted."""
        scene = Scene(stops_at=100, faults=down("mac", 90, 1000))
        seen = played(scene, after=self.ask_again)
        assert (seen.entry["state"], seen.entry["note"]) == (SETTLED, "stopped")
        assert seen.entry["spent_usd"] == pytest.approx(317 * catalogue.usd_per_second(JOB), rel=0.03)

    def test_it_stays_whole_while_modal_does_not_answer(self, monkeypatch, tmp_path):
        scene = Scene(stops_at=100, faults=down("mac", 90, FOREVER))
        seen = play(scene, monkeypatch, tmp_path, after=self.ask_again)
        assert seen.entry["state"] == UNCONFIRMED


def test_the_estimated_part_of_what_was_spent_is_told_apart(studio):
    entry = {"account": "modal", "pipeline_id": "p", "loop": 1, "step": "train", "worst_usd": 0.9}
    for name, usd, note in (("one", 0.2, ledger.ESTIMATE), ("two", 0.1, "succeeded")):
        ledger.reserve_gpu(studio.connection, job_id=name, **entry)
        ledger.settle(studio.connection, name, spent_usd=usd, note=note)
    assert ledger.committed(studio.connection, "modal")[0] == pytest.approx(0.3)
    assert ledger.estimated(studio.connection, "modal") == 0.2


def test_a_guard_cut_off_until_the_time_to_begin_has_passed_still_says_that_it_sent_nothing(played):
    """Without this word the studio could never settle the job, and its highest price stayed set aside."""

    def later(world, connection, trainer) -> None:
        world.clock.wait(2 * HOUR)
        gpu_job.clear_unconfirmed(connection, trainer)

    seen = played(Scene(faults=down("modal", 5.12, 900), stops_at=950), after=later)
    assert (seen.sent, seen.entry["state"], seen.entry["spent_usd"]) == (0, "settled", 0)


def drawn(seed: int) -> tuple[Scene, bool]:
    """A scene from its number, and whether its training has a reason to be stopped."""
    draw = random.Random(seed)
    training = Training(
        queue=draw.choice((2, 20, 200, 500, 700)),
        startup=draw.choice((5, 30, 100)),
        crashes=draw.random() < 0.4,
        work=draw.choice((60, 600, 1500, FOREVER)),
        again_after=draw.choice((1, 20, 200)),
    )
    if draw.random() < 0.2:
        training = replace(training, dies_after=draw.choice((3, 40, 400)))
    if draw.random() < 0.3:
        training = replace(training, moved_at=tuple(draw.uniform(0, 2500) for _ in range(draw.randint(1, 4))))
    watcher = Watcher(queue=draw.choice((1, 5, 40)), again_after=5)
    if draw.random() < 0.4:
        watcher = replace(watcher, moved_at=tuple(draw.uniform(0, 2600) for _ in range(draw.randint(1, 4))))
    faults = []
    for host in ("mac", "modal"):
        if draw.random() < 0.35:
            start = draw.choice((draw.uniform(0, 1), draw.uniform(0, 2500)))
            faults.append(down(host, start, start + draw.choice((1, 10, 120, 900))))
    guard_offline = draw.random() < 0.2
    if guard_offline:
        faults.append(once("sent train", OFFLINE, host="modal"))
    if draw.random() < 0.2:
        faults.append(once("sent guard", OFFLINE))
    scene = Scene(training=training, guard=watcher, faults=both(*faults), horizon=9 * HOUR)
    if draw.random() < 0.35:
        dies_at = draw.choice((draw.uniform(0, 0.6), draw.uniform(0, 2500)))
        scene = replace(scene, dies_at=dies_at, opens_at=draw.choice(((), (dies_at + 5,), (dies_at + HOUR,))))
    if draw.random() < 0.15:
        scene = replace(scene, stops_at=draw.uniform(0, 1500))
    if draw.random() < 0.3:
        start = draw.uniform(5, 2000)
        scene = replace(scene, sleeps=((start, start + draw.choice((300, 2 * HOUR))),))
    plain = not training.crashes and not training.moved_at and training.dies_after == FOREVER
    in_time = training.queue + training.startup < 550 and training.work <= 1500
    calm = not faults and not watcher.moved_at and scene.dies_at == FOREVER
    return scene, plain and in_time and calm


@pytest.mark.parametrize("seed", range(RANDOM_SCENES))
def test_a_scene_drawn_at_random_holds_the_rules(seed, monkeypatch, tmp_path):
    scene, healthy = drawn(seed)
    monkeypatch.setattr(gpu_job, "POLL_SECONDS", 10.0)
    seen = play(scene, monkeypatch, tmp_path)
    assert broken_rules(scene, seen, healthy=healthy) == [], (seed, scene, seen)


def test_the_guard_is_given_the_limits_that_were_priced():
    watch = modal_gpu.ModalTrainer(Path("studio.db"))._watch(JOB)
    assert watch["begin_seconds"] == STARTUP_MAX_SECONDS
    assert watch["life_seconds"] == life_seconds(JOB.max_seconds)
    assert watch["life_seconds"] + GUARD_LATE_SECONDS == most_paid_seconds(JOB.max_seconds)


def test_a_job_on_this_mac_is_not_ended_because_the_mac_slept(monkeypatch):
    """Both sleep together. A rented machine goes on, and so does its price."""
    slept = most_paid_seconds(JOB.max_seconds) + HOUR
    monkeypatch.setattr(gpu_job, "_age_seconds", lambda connection, job: slept)
    monkeypatch.setattr(gpu_job, "time", SimpleNamespace(monotonic=lambda: 10.0))
    context, update = SimpleNamespace(connection=None), SimpleNamespace(billed_seconds=0.0)
    assert not gpu_job._past_its_time(context, replace(JOB, gpu="mac"), update, 0.0)
    assert gpu_job._past_its_time(context, JOB, update, 0.0)
