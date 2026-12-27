"""Three trainings at once against the stand-in for Modal. The engine, the ledger, the guard and the job are
the real code, and what happens to one run must never reach the two others."""

from __future__ import annotations

import os
import random
import shutil
from dataclasses import replace

import modal.exception as errors
import modal_world
import pytest
from conftest import MODEL, PROJECTS, SONNET, Studio
from modal_world import FOREVER, HOUR, OFFLINE, Scene, Together, Training, Watcher, play_together
from studio.config import SIMULATED_FOLDER, Paths
from studio.db import initialise, session
from studio.settings import STARTING_SETTINGS, Version
from studio.trainer.fake import FakeTrainer
from test_guard import down, drawn, once

from studio import engine, gpu_job

METHODS = ("lora", "dora", "qlora")
VERSIONS = tuple(Version(method=name, learning_rate=2e-4) for name in METHODS)
HEALTHY = Scene()
CRASHES = Scene(training=Training(crashes=True))
RANDOM_SCENES = int(os.environ.get("STUDIO_RANDOM_SCENES", 40))
MAC_CALLS_SWEPT = 45
OF_ANOTHER_COPY = "llmlab-studio-of-another-copy"
LONG_WORK_UNDER_THE_LIMIT_OF_TEN_MINUTES = 500
LONG = Scene(training=Training(work=LONG_WORK_UNDER_THE_LIMIT_OF_TEN_MINUTES))


@pytest.fixture(scope="module")
def approved(tmp_path_factory):
    """A studio where a comparison of three methods is approved and nothing is sent."""
    home = tmp_path_factory.mktemp("approved") / SIMULATED_FOLDER
    home.mkdir()
    initialise(home / "studio.db")
    paths = Paths(home=home, projects=PROJECTS)
    with session(paths.database) as connection:
        studio = Studio(paths, connection, FakeTrainer(home))
        first = engine.create(
            connection,
            paths,
            project_id="emoji",
            trainer="fake",
            writer="stand-in",
            model=MODEL,
            new_examples=75,
            max_loops=1,
            writer_model=SONNET,
            pilot_model=SONNET,
            claude_ceiling_usd=0.0,
            settings=STARTING_SETTINGS.model_copy(update={"gpu": "L4", "batch_size": 16, "most_minutes": 30}),
            score_tests=False,
            keep_weights=False,
            benchmarks=[],
            focus="",
            versions=VERSIONS,
        )
        studio.advance(first)
        studio.approve_examples(first)
        studio.advance(first)
        plan = studio.step(first, "price")["outputs"]["together"]
        decision = {
            "settings": plan["settings"],
            "approved_usd": plan["worst_usd"],
            "versions": [version.model_dump() for version in VERSIONS],
            "at": "test",
        }
        engine.decide(connection, paths, studio.trainer, first, "price", decision)
        connection.execute("UPDATE pipelines SET trainer = 'real'")
        connection.execute("UPDATE ledger SET account = 'modal' WHERE account = 'fake'")
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return home


@pytest.fixture
def play(approved, tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_job, "POLL_SECONDS", 10.0)

    def run(scene: Together):
        home = tmp_path / str(random.random())[2:] / SIMULATED_FOLDER
        shutil.copytree(approved, home)
        seen = list(play_together(scene, monkeypatch, Paths(home=home, projects=PROJECTS)).values())
        assert broken(scene, seen) == [], (scene, seen)
        return seen

    return run


def broken(scene: Together, seen: list) -> list[str]:
    """The rules that hold for each run, whatever happens to it and to the others."""
    found = []
    closed = scene.dies_at < FOREVER or scene.dies_at_call or scene.dies_once_held
    back = not closed or any(scene.opens_at)
    for place, (job, run) in enumerate(zip(scene.jobs, seen, strict=True)):
        stopped = job.stops_at < FOREVER or scene.stops_all_at < FOREVER
        states = [row["state"] for row in run.ledger]
        rules = {
            "it cost more than its highest price": run.cost > run.approved_usd,
            "it was trained twice": run.sent > 1 or run.finished > 1 or len(run.ledger) > 1,
            "it was forgotten": back
            and (run.training in ("todo", "running") or (run.status == "running" and run.training != "done")),
            "its reservation stays open": back and any(state != "settled" for state in states),
            "it was settled while its machine runs": "settled" in states and run.left_running > 0,
            "it was counted below its cost": back
            and sum(row["spent_usd"] for row in run.ledger) + 0.002 < run.least_cost,
            "its finished training was lost": back
            and run.finished
            and not stopped
            and run.training != "done",
        }
        found += [f"{METHODS[place]}: {rule}" for rule, wrong in rules.items() if wrong]
    if sum(run.cost for run in seen) > sum(run.approved_usd for run in seen):
        found.append("together they cost more than what was approved")
    return found


def test_three_healthy_trainings_run_at_the_same_time_and_each_is_sent_once(play):
    seen = play(Together(jobs=(HEALTHY,) * 3))
    assert [(run.training, run.sent, run.finished) for run in seen] == [("done", 1, 1)] * 3


TROUBLES = {
    "it never begins": lambda: CRASHES,
    "it fails": lambda: Scene(training=Training(raises=ValueError("bad"))),
    "it is stopped": lambda: Scene(
        training=Training(work=LONG_WORK_UNDER_THE_LIMIT_OF_TEN_MINUTES), stops_at=100
    ),
    "it is refused": lambda: Scene(faults=once("send guard", errors.NotFoundError("no guard"))),
    "its app is refused": lambda: Scene(faults=once("deploy", RuntimeError("odd"))),
    "its guard is away": lambda: Scene(
        training=Training(crashes=True),
        guard=Watcher(moved_at=(30,), again_after=HOUR),
        faults=once("sent train", OFFLINE, host="modal"),
    ),
    "its guard comes back late and stops its app": lambda: Scene(
        training=Training(crashes=True), faults=once("sent train", OFFLINE, host="modal")
    ),
    "the studio can't reach it": lambda: Scene(faults=down("mac", 20, HOUR)),
}


@pytest.mark.parametrize("trouble", TROUBLES)
@pytest.mark.parametrize("place", range(3))
def test_the_trouble_of_one_run_never_reaches_the_others(play, trouble, place):
    seen = play(Together(jobs=tuple(TROUBLES[trouble]() if at == place else LONG for at in range(3))))
    others = [run for at, run in enumerate(seen) if at != place]
    assert [(run.training, run.finished) for run in others] == [("done", 1)] * 2, trouble


def test_one_that_cannot_be_sent_gives_its_amount_back_and_the_others_go_on(play):
    seen = play(Together(jobs=(HEALTHY, TROUBLES["it is refused"](), HEALTHY)))
    assert [run.training for run in seen] == ["done", "failed", "done"]
    assert (seen[1].sent, seen[1].ledger[0]["state"], seen[1].ledger[0]["spent_usd"]) == (0, "settled", 0)


def test_stop_all_ends_every_machine(play):
    seen = play(Together(jobs=(LONG,) * 3, stops_all_at=200))
    assert [(run.training, run.left_running) for run in seen] == [("stopped", 0)] * 3
    assert all(run.paid_seconds < 260 for run in seen)


def test_a_studio_that_closes_once_the_sum_is_held_sends_each_run_once_when_it_reopens(play):
    seen = play(Together(jobs=(HEALTHY,) * 3, dies_once_held=True, opens_at=(300,)))
    assert [(run.training, run.sent) for run in seen] == [("done", 1)] * 3


def test_a_training_of_another_copy_refuses_all_three_and_frees_what_was_set_aside(play, monkeypatch):
    install = modal_world._install

    def with_another_copy(world, *others) -> None:
        install(world, *others)
        world.deployed.add(OF_ANOTHER_COPY)
        world.up[OF_ANOTHER_COPY, "train"] = 1

    monkeypatch.setattr(modal_world, "_install", with_another_copy)
    seen = play(Together(jobs=(HEALTHY,) * 3))
    for run in seen:
        assert (run.sent, run.status, run.cost) == (0, "failed", 0)
        assert [(row["state"], row["spent_usd"]) for row in run.ledger] == [("settled", 0)]


def test_a_studio_that_never_reopens_leaves_nothing_running(play):
    seen = play(Together(jobs=(HEALTHY, CRASHES, HEALTHY), dies_at=1))
    assert [run.left_running for run in seen] == [0, 0, 0]


@pytest.mark.parametrize("call", range(1, MAC_CALLS_SWEPT + 1))
def test_a_studio_that_closes_at_any_call_sends_each_run_once_or_releases_it(play, call):
    """The sending of three runs takes fewer calls than are swept here."""
    seen = play(Together(jobs=(HEALTHY,) * 3, dies_at_call=call, opens_at=(120,)))
    for run in seen:
        assert (run.sent, run.training) in ((1, "done"), (0, "stopped")), "sent once, or released"


def test_a_mac_that_sleeps_while_they_are_sent_loses_none(play):
    for start in (0, 0.2, 0.4, 1, 30):
        seen = play(Together(jobs=(HEALTHY,) * 3, sleeps=((start, start + 2 * HOUR),)))
        assert [run.training for run in seen] == ["done"] * 3, start


def drawn_together(seed: int) -> tuple[Together, list[bool]]:
    draw = random.Random(seed)
    alone = [drawn(draw.randrange(10**6)) for _ in range(3)]
    jobs, calm = [], []
    for scene, healthy in alone:
        kept = draw.random() < 0.4
        work = scene.training.work
        if LONG_WORK_UNDER_THE_LIMIT_OF_TEN_MINUTES < work < FOREVER:
            work = LONG_WORK_UNDER_THE_LIMIT_OF_TEN_MINUTES
        scene = replace(scene, training=replace(scene.training, work=work))
        jobs.append(HEALTHY if kept else replace(scene, dies_at=FOREVER, opens_at=(), sleeps=()))
        calm.append(kept or (healthy and scene.stops_at == FOREVER))
    scene = Together(jobs=tuple(jobs))
    if draw.random() < 0.4:
        dies_at = draw.choice((draw.uniform(0, 1.5), draw.uniform(0, 2500)))
        scene = replace(scene, dies_at=dies_at, opens_at=(dies_at + draw.choice((5, 600, HOUR)),))
        calm = [False] * 3
    if draw.random() < 0.15:
        scene = replace(scene, stops_all_at=draw.uniform(0, 1500))
        calm = [False] * 3
    if draw.random() < 0.3:
        start = draw.uniform(0, 2000)
        scene = replace(scene, sleeps=((start, start + draw.choice((300, 2 * HOUR))),))
    return scene, calm


@pytest.mark.parametrize("seed", range(RANDOM_SCENES))
def test_three_runs_drawn_at_random_hold_the_rules(play, seed):
    scene, calm = drawn_together(seed)
    seen = play(scene)
    for healthy, run in zip(calm, seen, strict=True):
        assert not healthy or run.training == "done", ("a healthy run was reached", seed, scene, seen)
