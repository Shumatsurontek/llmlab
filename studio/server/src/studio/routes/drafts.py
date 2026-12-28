"""A use case made from one sentence, and the Claude account."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI

from studio import claude_cli
from studio.config import Paths
from studio.db import get_setting, set_setting
from studio.drafts import desk, make
from studio.errors import StudioError
from studio.pipeline.context import CONFIG_DIR_SETTING
from studio.routes.bodies import (
    Body,
    ClaudeSettings,
    Correction,
    Database,
    DraftAnswers,
    DraftRows,
    DraftWords,
    OwnMessages,
    Sentence,
)
from studio.trainer import Trainer
from studio.writer import writer_of


def add(app: FastAPI, paths: Paths, trainer: Trainer, start_drafting: Callable) -> None:
    @app.get("/api/drafts")
    def list_drafts(connection: Database) -> dict:
        return {"drafts": desk.listed(connection)}

    @app.post("/api/drafts")
    def propose_use_case(body: Sentence, connection: Database) -> dict:
        work = desk.propose(
            connection, **body.model_dump(), writer=writer_of(trainer.name), trainer=trainer.name
        )
        start_drafting(work)
        return desk.view(connection, work.draft)

    @app.get("/api/drafts/{draft_id}")
    def read_draft(draft_id: str, connection: Database) -> dict:
        return desk.view(connection, draft_id)

    @app.post("/api/drafts/{draft_id}/open")
    def open_draft(draft_id: str, body: DraftAnswers, connection: Database) -> dict:
        return desk.open_draft(connection, draft_id, body.answers)

    @app.post("/api/drafts/{draft_id}/words")
    def change_draft(draft_id: str, body: DraftWords, connection: Database) -> dict:
        return desk.change(connection, draft_id, **body.model_dump())

    @app.post("/api/drafts/{draft_id}/write")
    def write_rows(draft_id: str, body: DraftRows, connection: Database) -> dict:
        work = desk.ask_for_rows(
            connection,
            paths,
            draft_id,
            **body.model_dump(),
            writer=writer_of(trainer.name),
            trainer=trainer.name,
        )
        start_drafting(work)
        return desk.view(connection, draft_id)

    @app.post("/api/drafts/{draft_id}/stop")
    def stop_draft(draft_id: str, _: Body, connection: Database) -> dict:
        return desk.stop(connection, draft_id)

    @app.post("/api/drafts/{draft_id}/test")
    def correct_test(draft_id: str, body: Correction, connection: Database) -> dict:
        return desk.correct(connection, draft_id, body.row, body.answer)

    @app.post("/api/drafts/{draft_id}/test/own")
    def add_own_messages(draft_id: str, body: OwnMessages, connection: Database) -> dict:
        return desk.add_own(connection, draft_id, body.text)

    @app.post("/api/drafts/{draft_id}/test/read")
    def mark_test_read(draft_id: str, _: Body, connection: Database) -> dict:
        return desk.mark_read(connection, draft_id)

    @app.post("/api/drafts/{draft_id}/use-case")
    def make_use_case(draft_id: str, _: Body, connection: Database) -> dict:
        return make.create(connection, paths, draft_id, writer=writer_of(trainer.name))

    @app.delete("/api/drafts/{draft_id}")
    def delete_draft(draft_id: str, connection: Database) -> dict:
        desk.delete(connection, draft_id)
        return {"ok": True}

    @app.get("/api/claude")
    def claude(connection: Database) -> dict:
        folder = get_setting(connection, CONFIG_DIR_SETTING) or ""
        return {"config_dir": folder, **claude_cli.account(folder)}

    @app.post("/api/claude")
    def set_claude(body: ClaudeSettings, connection: Database) -> dict:
        folder = body.config_dir.strip()
        if folder and not Path(folder).expanduser().is_dir():
            raise StudioError(f"{folder} is not a folder on this Mac")
        set_setting(connection, CONFIG_DIR_SETTING, folder)
        return {"config_dir": folder, **claude_cli.account(folder)}
