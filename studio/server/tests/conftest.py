from __future__ import annotations

import os
import stat
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
from studio.config import SIMULATED_FOLDER, TRAINER_VARIABLE, Paths
from studio.db import initialise, session
from studio.settings import STARTING_SETTINGS
from studio.trainer.fake import FAULT_VARIABLE, SPEED_VARIABLE, FakeTrainer

from studio import engine
from studio.projects import load_project

PROJECTS = Path(__file__).parents[2] / "projects"
MODEL = "LiquidAI/LFM3-1.7B"
SONNET = "claude-sonnet-5-6"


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
def every_simulated_version_gets_a_proposal(monkeypatch):
    """The simulated scores are drawn at random, and a high one would end the run."""
    monkeypatch.setattr("studio.pilot.STAND_IN_STOPS_AT", 101)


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
