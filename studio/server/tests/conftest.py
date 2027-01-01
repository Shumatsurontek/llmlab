from __future__ import annotations

import json
import os
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from studio.api import create_app
from studio.config import SIMULATED_FOLDER, TRAINER_VARIABLE, Paths
from studio.db import dumps, initialise, session
from studio.power import Gate
from studio.settings import STARTING_SETTINGS
from studio.trainer.fake import FAULT_VARIABLE, SPEED_VARIABLE, FakeTrainer

from studio import best_prompt, engine, measure, other_prompts
from studio.projects import load_project

PROJECTS = Path(__file__).parents[2] / "projects"
MODEL = "LiquidAI/LFM3-1.7B"
SONNET = "claude-sonnet-5-6"
ORIGIN = "http://127.0.0.1:4600"
MOST_JOBS = 20
MOST_POLLS = 500


@pytest.fixture(autouse=True)
def no_real_machine(monkeypatch, tmp_path):
    """No test, and no process a test starts, can reach the person's Modal account or train for real."""
    monkeypatch.setenv(TRAINER_VARIABLE, "fake")
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "no-modal-login.toml"))
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setenv(SPEED_VARIABLE, "3000")
    monkeypatch.delenv(FAULT_VARIABLE, raising=False)
    monkeypatch.setattr("studio.gpu_job.POLL_SECONDS", 0.02)
    monkeypatch.setattr("studio.gpu_job.POLL_ERROR_BACKOFF_SECONDS", 0.05)


@pytest.fixture(autouse=True)
def a_mac_on_mains(monkeypatch):
    """The studio waits for the charger, and a test on the real battery would wait with it for hours."""

    def plugged_in() -> str:
        return "Now drawing from 'AC Power'\n -InternalBattery-0\t100%; charged; present: true"

    monkeypatch.setattr("studio.power.read", plugged_in)
    monkeypatch.setattr(Gate.__init__, "__defaults__", (plugged_in,))


@pytest.fixture(autouse=True)
def every_simulated_version_gets_a_proposal(monkeypatch):
    """The simulated scores are drawn at random, and a high one would end the run."""
    monkeypatch.setattr("studio.pilot.STAND_IN_STOPS_AT", 101)


@pytest.fixture
def one_token_a_word(monkeypatch):
    """The same count on every Mac, whether the tokenizers of the models are there or not."""
    monkeypatch.setattr("studio.traces.lengths.count", lambda texts, _: [len(text.split()) for text in texts])


@pytest.fixture
def paths(tmp_path) -> Paths:
    home = tmp_path / "home" / SIMULATED_FOLDER
    home.mkdir(parents=True)
    initialise(home / "studio.db")
    return Paths(home=home, projects=PROJECTS)


@pytest.fixture
def connection(paths):
    with session(paths.database) as opened:
        yield opened


@pytest.fixture
def trainer(paths) -> FakeTrainer:
    return FakeTrainer(paths.home)


@pytest.fixture
def client(paths, trainer):
    """The studio's page, without the worker: a test does the work itself, when it wants."""
    app = create_app(paths, trainer, None, with_worker=False)
    with TestClient(app, base_url=ORIGIN, headers={"origin": ORIGIN}) as opened:
        yield opened


@pytest.fixture
def studio(paths, connection, trainer):
    return Studio(paths, connection, trainer)


class Studio:
    def __init__(self, paths, connection, trainer) -> None:
        self.paths, self.connection, self.trainer = paths, connection, trainer
        self.project = load_project(paths.projects, "emoji")

    def create(
        self,
        *,
        loops: int = 1,
        examples: int = 75,
        writer: str = "stand-in",
        ceiling: float = 0.0,
        score_tests: bool = True,
        keep_weights: bool = False,
        benchmarks: tuple[str, ...] = (),
        focus: str = "",
        project: str = "emoji",
        model: str = MODEL,
        trainer: str = "fake",
        versions: tuple = (),
        **settings,
    ) -> str:
        return engine.create(
            self.connection,
            self.paths,
            project_id=project,
            trainer=trainer,
            writer=writer,
            model=model,
            new_examples=examples,
            max_loops=loops,
            writer_model=SONNET,
            pilot_model=SONNET,
            claude_ceiling_usd=ceiling,
            settings=STARTING_SETTINGS.model_copy(update={"gpu": "L4", "batch_size": 16, **settings}),
            score_tests=score_tests,
            keep_weights=keep_weights,
            benchmarks=list(benchmarks),
            focus=focus,
            versions=versions,
        )

    def advance(self, pipeline_id: str) -> str:
        return engine.advance(self.connection, self.paths, self.trainer, pipeline_id, lambda _: None)

    def approve_examples(self, pipeline_id: str) -> None:
        engine.decide(
            self.connection, self.paths, self.trainer, pipeline_id, "approve", {"by": "person", "at": "test"}
        )

    def approve_price(self, pipeline_id: str) -> None:
        plan = self.step(pipeline_id, "price")["outputs"]
        decision = {"settings": plan["settings"], "approved_usd": plan["worst_usd"], "at": "test"}
        engine.decide(self.connection, self.paths, self.trainer, pipeline_id, "price", decision)

    def to_training(self, **options) -> str:
        pipeline_id = self.create(**options)
        assert self.advance(pipeline_id) == "waiting"
        self.approve_examples(pipeline_id)
        assert self.advance(pipeline_id) == "waiting"
        self.approve_price(pipeline_id)
        return pipeline_id

    def choose_prompt(self, best="examples", fast="examples", *, model: str = MODEL, project=None) -> None:
        """A choice made on messages kept aside, without the messages: most tests aren't about it."""
        project = project or self.project
        scores = {best: 0.6, fast: 0.6 if best == fast else 0.5}
        lines = [
            {
                **{"name": name, "label": measure.label(project, name), "score": scores.get(name, 0.3)},
                **{"low": 0.2, "high": 0.7, "seconds": 1.0},
            }
            for name in measure.baselines(project, model)
        ]
        prompts = best_prompt.prompts_digest(project, model)
        best_prompt.save(
            self.connection,
            project,
            model,
            **{"made": "chosen", "prompts": prompts, "count": 200, "lines": lines, "seconds": 5.0},
        )

    def score_every_prompt(self) -> None:
        """What the worker does after a first run, until the version meets the best prompt."""
        for row in self.connection.execute("SELECT project, model FROM other_prompts").fetchall():
            project = load_project(self.paths.holding(row["project"]), row["project"])
            if best_prompt.chosen(self.connection, project, row["model"]) is None:
                self.choose_prompt(model=row["model"], project=project)
        for _ in range(MOST_JOBS):
            if other_prompts.next_asked(self.connection) is None:
                return
            engine._work_once(self.paths, self.trainer)
        raise AssertionError("the other prompts never end")

    def play(self, job) -> dict:
        call = self.trainer.submit(job)
        for _ in range(MOST_POLLS):
            update = self.trainer.poll(job, call, 0)
            if update.state not in ("starting", "running"):
                assert update.state == "succeeded", update.error
                return update.result
            time.sleep(0.02)
        raise AssertionError("the simulated job never ends")

    def as_before_the_choice(self, pipeline_id: str, loop: int = 1) -> dict:
        """The same run as an earlier studio left it: every prompt on the tests, the best one chosen there."""
        model = self.pipeline(pipeline_id)["config"]["model"]
        for name in measure.baselines(self.project, model):
            tasks = other_prompts._tasks(self.connection, self.project, model, name)
            if tasks:
                job = other_prompts._job(self.paths, self.trainer, self.project, model, tasks)
                result = self.play(job)
                other_prompts._keep(self.connection, self.trainer, self.project, model, name, result)
        scored = [self.step(pipeline_id, "score", one)["outputs"] for one in range(1, loop + 1)]
        told = measure.comparison(
            self.connection, self.paths.projects, self.project, scored, chosen={"on": measure.ON_TEST}
        )
        for test in told["tests"]:
            assert test.pop("chosen_on") == measure.ON_TEST
        self.connection.execute(
            "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND loop = ? AND name = 'compare'",
            (dumps(told), pipeline_id, loop),
        )
        self.connection.execute("DELETE FROM other_prompts")
        return json.loads(dumps(told))

    def pipeline(self, pipeline_id: str) -> dict:
        return engine.get(self.connection, pipeline_id)

    def step(self, pipeline_id: str, name: str, loop: int | None = None) -> dict:
        loop = loop or self.pipeline(pipeline_id)["loop"]
        steps = engine.steps_of(self.connection, pipeline_id)
        return next(s for s in steps if s["loop"] == loop and s["name"] == name)

    def ledger(self, account: str = "fake") -> list[dict]:
        rows = self.connection.execute(
            "SELECT * FROM ledger WHERE account = ? ORDER BY created_at", (account,)
        )
        return [dict(row) for row in rows]


def wait_until(condition, seconds: float = 10.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the condition never became true"
        time.sleep(0.02)


@pytest.fixture
def closes(monkeypatch):
    """The studio closes just after a job of the queue has started."""

    def closed(*_, **__):
        raise KeyboardInterrupt

    @contextmanager
    def closing():
        with monkeypatch.context() as patched, pytest.raises(KeyboardInterrupt):
            patched.setattr("studio.local_job.follow", closed)
            yield

    return closing


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    """Installs a script in place of `claude` and returns the folder where it records what it received."""

    def install(body: str) -> Path:
        seen = tmp_path / "seen"
        seen.mkdir(exist_ok=True)
        script = tmp_path / "claude"
        script.write_text(f"#!{sys.executable}\nimport json, os, sys, time\nSEEN = {str(seen)!r}\n{body}\n")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("STUDIO_CLAUDE", str(script))
        return seen

    assert os.name == "posix"
    return install
