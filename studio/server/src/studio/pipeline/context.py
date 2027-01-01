"""What a step knows of its run."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from studio.config import Paths
from studio.db import add_event, dumps, get_setting
from studio.limits import MISTAKE_TOKENS
from studio.mistakes import ASKED
from studio.projects import Project
from studio.settings import saved
from studio.trainer import Trainer

CONFIG_DIR_SETTING = "claude_config_dir"


@dataclass(frozen=True, kw_only=True)
class Context:
    connection: sqlite3.Connection
    paths: Paths
    project: Project
    trainer: Trainer
    pipeline: dict
    loop: int
    step: str
    decision: dict | None

    @property
    def id(self) -> str:
        return self.pipeline["id"]

    @property
    def config(self) -> dict:
        return self.pipeline["config"]

    @property
    def writer(self) -> str:
        return self.pipeline["writer"]

    @property
    def folder(self) -> Path:
        return self.paths.run_dir(self.id, self.loop)

    @property
    def most_tokens(self) -> int:
        """A corrected game is read after two solved ones, so it is longer than the games of its use case."""
        return MISTAKE_TOKENS if ASKED in self.config else self.project.most_tokens

    def should_stop(self) -> bool:
        row = self.connection.execute(
            "SELECT stop_requested FROM pipelines WHERE id = ?", (self.id,)
        ).fetchone()
        return bool(row["stop_requested"])

    def emit(self, kind: str, **payload) -> None:
        add_event(self.connection, self.id, self.loop, self.step, kind, payload)

    def outputs(self, step: str, loop: int | None = None) -> dict:
        row = self.connection.execute(
            "SELECT outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = ?",
            (self.id, loop or self.loop, step),
        ).fetchone()
        return {} if row is None else saved(row["outputs"])

    def save_inputs(self, inputs: dict) -> None:
        self.connection.execute(
            "UPDATE steps SET inputs = ? WHERE pipeline_id = ? AND loop = ? AND name = ?",
            (dumps(inputs), self.id, self.loop, self.step),
        )

    def claude_dir(self) -> str:
        return get_setting(self.connection, CONFIG_DIR_SETTING) or ""


def requested(context: Context) -> dict:
    """What this loop should do: the person's choices in loop 1, then the proposal of the loop before."""
    if context.loop == 1:
        return {
            "settings": context.config["settings"],
            "new_examples": context.config["new_examples"],
            "focus": context.config.get("focus", ""),
            "proposal": None,
        }
    proposal = context.outputs("propose", context.loop - 1)
    return {
        "settings": proposal["settings"],
        "new_examples": context.config.get("accepted_examples", {}).get(
            str(context.loop), proposal["new_examples"]
        ),
        "focus": proposal["focus"],
        "proposal": proposal,
    }
