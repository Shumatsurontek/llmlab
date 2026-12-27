"""Two copies of the studio on one Modal account. Each counts its own spending only, so they never train at
once. Modal is the stand-in, and the sending is the real code."""

from __future__ import annotations

import os
import random
from dataclasses import replace
from types import SimpleNamespace

import modal.exception as errors
import pytest
from modal_world import JOB, START, ClockLock, Killed, MovedTrainer, Scene, Training, Watcher, World, _install
from studio.errors import StepFailed
from studio.limits import MAX_OTHER_APPS, SENDER_KEPT_SECONDS
from studio.trainer.modal_gpu import SENDER_KEY, SHARED_APP, own_app

from studio import db

LONG = Training(work=1500)


class LockOfEachCopy:
    """Two copies are two processes, so what one locks never holds the other."""

    def __init__(self, clock) -> None:
        self._clock, self._locks = clock, {}

    def _own(self) -> ClockLock:
        return self._locks.setdefault(self._clock.actor.copy, ClockLock(self._clock))

    def __enter__(self) -> None:
        self._own().__enter__()

    def __exit__(self, *_) -> None:
        self._own().__exit__()


class Copy:
    """A studio with its own ledger, on the same account."""

    def __init__(self, world: World, folder, name: str) -> None:
        self.world, self.name, self.database = world, name, folder / f"{name}.db"
        db.initialise(self.database)
        self.trainer = MovedTrainer(self.database)
        self.sent, self.refused = [], []

    def job(self, number: int = 1, *, app: str | None = None):
        one = f"{self.name}{number}-1-train-x"
        return replace(JOB, id=one, app=own_app(one) if app is None else app)

    def reserve(self, job) -> None:
        with db.session(self.database) as connection:
            connection.execute(
                "INSERT INTO ledger VALUES (?, 'modal', ?, 1, 'train', 'open', 0.9, 0, '', '', NULL)",
                (job.id, job.id.split("-")[0]),
            )

    def send(self, job) -> None:
        self.world.clock.actor.copy = self.name
        self.reserve(job)
        try:
            self.trainer.submit(job)
            self.sent.append(self.world.at)
        except StepFailed as refusal:
            self.refused.append(str(refusal))


@pytest.fixture
def account(monkeypatch, tmp_path):
    """Runs what each copy does, from its own moment, on one account."""

    def open_account(scene: Scene = Scene(training=LONG)) -> SimpleNamespace:  # noqa: B008
        world = World(scene)
        world.studio = SimpleNamespace(dead=False)
        _install(world, monkeypatch, tmp_path)
        for lock in ("DEPLOYING", "SENDING"):
            monkeypatch.setattr(f"studio.trainer.modal_gpu.{lock}", LockOfEachCopy(world.clock))

        def play(*acts) -> list:
            def at(moment: float, act):
                def body() -> None:
                    world.clock.wait(moment)
                    act()

                return body

            actors = [world.clock.spawn(at(moment, act), host="mac") for moment, act in acts]
            world.clock.run()
            for actor in actors:
                if actor.error is not None:
                    raise actor.error
            return actors

        return SimpleNamespace(world=world, copy=lambda name: Copy(world, tmp_path, name), play=play)

    return open_account


def trainings(world: World) -> list:
    return [call for call in world.calls.values() if call.name == "train"]


def test_a_training_of_another_copy_refuses_and_nothing_is_sent(account):
    here = account()
    first, second = here.copy("a"), here.copy("b")
    job = first.job()
    here.play((0, lambda: first.send(job)), (400, lambda: second.send(second.job())))
    assert len(first.sent) == 1 and second.sent == []
    assert job.app in second.refused[0] and "nothing was sent" in second.refused[0]
    assert len(trainings(here.world)) == 1


@pytest.mark.parametrize("scene", [{"training": replace(LONG, queue=500)}, {"guard": Watcher(queue=500)}])
def test_one_that_waits_for_a_machine_counts_as_well(account, scene):
    here = account(Scene(**{"training": LONG, **scene}))
    first, second = here.copy("a"), here.copy("b")
    here.play((0, lambda: first.send(first.job())), (300, lambda: second.send(second.job())))
    assert (len(first.sent), second.sent) == (1, [])


def test_three_of_the_same_copy_go_together(account):
    here = account()
    one = here.copy("a")
    here.play(*((0.01 * n, lambda n=n: one.send(one.job(n))) for n in range(1, 4)))
    assert len(one.sent) == 3 and one.refused == []


def test_an_app_that_is_still_listed_without_a_machine_refuses_nothing(account):
    here = account(Scene(training=Training(work=50)))
    first, second = here.copy("a"), here.copy("b")
    job = first.job()
    here.play((0, lambda: first.send(job)), (2000, lambda: second.send(second.job())))
    assert job.app in here.world.deployed - here.world.stopped
    assert len(second.sent) == 1


def test_a_studio_from_before_shares_one_app_and_is_seen_too(account):
    here = account()
    old, new = here.copy("a"), here.copy("b")

    def as_before() -> None:
        here.world.deploy(SHARED_APP)
        here.world._spawn(SHARED_APP, "train", old.trainer._watch(old.job(app=""))["job"])

    here.play((0, as_before), (200, lambda: new.send(new.job())))
    assert new.sent == [] and SHARED_APP in new.refused[0]


def test_other_apps_of_the_account_are_nobodys_business(account):
    here = account()
    one = here.copy("a")

    def others() -> None:
        for name in ("llmlab-studios", "my-app", "llmlab"):
            here.world.deploy(name)
            here.world.up[name, "train"] = 1

    here.play((0, others), (10, lambda: one.send(one.job())))
    assert len(one.sent) == 1


@pytest.mark.parametrize("what", ["list apps", "stats", "put", "get"])
def test_when_modal_does_not_answer_nothing_is_sent(account, what):
    def down(host, asked, at):
        return errors.ServiceError("down") if host == "mac" and asked == what and at > 1.5 else None

    here = account(
        Scene(training=LONG, slow=lambda host, asked: 2 if asked == "deploy" else 0.05, faults=down)
    )
    one = here.copy("a")
    here.play(
        (0, lambda: here.world.deployed.add(own_app("other"))),
        (0, lambda: one.send(one.job())),
    )
    assert one.sent == [] and "did not say" in one.refused[0]
    assert here.world.calls == {}


def test_a_list_that_modal_no_longer_offers_refuses(account):
    here = account()
    here.world.Environment = SimpleNamespace()
    one = here.copy("a")
    here.play((0, lambda: one.send(one.job())))
    assert "AttributeError" in one.refused[0] and here.world.calls == {}


def test_too_many_apps_to_look_at_is_said(account):
    here = account()
    here.world.deployed |= {own_app(f"old{n}") for n in range(MAX_OTHER_APPS + 1)}
    one = here.copy("a")
    here.play((0, lambda: one.send(one.job())))
    assert "too many to check" in one.refused[0]


def test_a_settled_training_that_still_has_a_machine_refuses_the_next(account):
    here = account()
    one = here.copy("a")
    job = one.job()

    def settled_too_early() -> None:
        with db.session(one.database) as connection:
            connection.execute("UPDATE ledger SET state = 'settled'")
        one.send(one.job(2))

    here.play((0, lambda: one.send(job)), (400, settled_too_early))
    assert len(one.sent) == 1 and "earlier training of this studio" in one.refused[0]
    assert job.app in one.refused[0]


def test_an_idle_app_that_could_not_be_closed_is_closed_at_the_next_sending(account):
    here = account(Scene(training=Training(work=50)))
    one, other = here.copy("a"), here.copy("b")
    job, left = one.job(), own_app("left")

    def later() -> None:
        with db.session(one.database) as connection:
            connection.execute("UPDATE ledger SET state = 'settled'")
        one.send(one.job(2))

    here.play((0, lambda: one.send(job)), (0, lambda: here.world.deployed.add(left)), (2000, later))
    assert len(one.sent) == 2 and job.app in here.world.stopped
    assert left not in here.world.stopped, "it belongs to another copy"
    assert other.sent == []


def test_a_refusal_gives_the_turn_back(account):
    here = account()
    first, second = here.copy("a"), here.copy("b")
    here.play((0, lambda: first.send(first.job())), (400, lambda: second.send(second.job())))
    assert (here.world.kept.get(SENDER_KEY) or {}).get("job") != second.job().id


def test_the_turn_of_a_studio_that_died_ends_by_itself(account):
    here = account(Scene(training=LONG, dies_on="list apps"))
    first, second = here.copy("a"), here.copy("b")
    here.world.studio.dead = False

    def dies() -> None:
        with pytest.raises(Killed):
            first.send(first.job())

    here.play(
        (0, dies),
        (30, lambda: second.send(second.job())),
        (SENDER_KEPT_SECONDS + 30, lambda: second.send(second.job(2))),
    )
    assert "is sending" in second.refused[0] and len(second.sent) == 1


@pytest.mark.parametrize("seed", range(int(os.environ.get("STUDIO_RANDOM_COPIES", 60))))
def test_two_copies_that_send_at_the_same_moment_never_both_train(account, seed):
    """Every call takes its own time, and Modal's list may be up to a minute late."""
    draw = random.Random(seed)
    here = account(Scene(training=LONG, slow=lambda host, what: draw.uniform(0.01, 3)))
    world, late = here.world, draw.choice((0, 5, 60))
    if draw.random() < 0.5:
        world.kept[SENDER_KEY] = {"job": "gone", "at": START - 10 * SENDER_KEPT_SECONDS}
    listed, function = world._listed, world._function

    def old(calls):
        return [call for call in calls if world.clock.now - call.since < late and not call.over]

    spawn = world._spawn

    def noted(app, name, sent):
        call = spawn(app, name, sent)
        world.calls[call.object_id].since = world.clock.now
        return call

    def late_list() -> list:
        hidden = {call.app for call in old([c for c in world.calls.values() if hasattr(c, "since")])}
        return [app for app in listed() if app.name not in hidden]

    def late_function(app, name):
        real = function(app, name)

        def stats():
            found = real.get_current_stats()
            unseen = old([c for c in world.calls.values() if hasattr(c, "since") and c.app == app])
            return SimpleNamespace(num_total_runners=0, backlog=0) if unseen else found

        return SimpleNamespace(spawn=lambda sent: noted(app, name, sent), get_current_stats=stats)

    world._listed = late_list
    world.Function = SimpleNamespace(from_name=late_function)
    copies = [here.copy("a"), here.copy("b")]
    acts = [
        (draw.uniform(0, 20), lambda one=one, n=n: one.send(one.job(n)))
        for one in copies
        for n in range(1, draw.choice((2, 4)))
    ]
    here.play(*acts)
    assert sorted(bool(one.sent) for one in copies) == [False, True], "exactly one of them trains"
    for one in copies:
        assert all("nothing was sent" in why for why in one.refused)
