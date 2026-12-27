"""The conversations with Saphira."""

from __future__ import annotations

import threading
from collections.abc import Callable

from fastapi import FastAPI

from studio import advice, saphira
from studio.config import Paths
from studio.projects import Project
from studio.routes.bodies import AskSaphira, Body, Database, FilesForSaphira
from studio.trainer import Trainer
from studio.writer import writer_of


def add(
    app: FastAPI,
    paths: Paths,
    trainer: Trainer,
    quit_event: threading.Event,
    use_case: Callable[[str], Project],
) -> None:
    @app.get("/api/projects/{project_id}/talk")
    def read_talk(project_id: str, connection: Database, talk: str | None = None) -> dict:
        return saphira.talk(connection, use_case(project_id).id, talk)

    @app.post("/api/projects/{project_id}/talk")
    def ask_saphira(project_id: str, body: AskSaphira, connection: Database) -> dict:
        about = body.about.model_dump(exclude_none=True) if body.about else {}
        return saphira.ask(
            connection,
            paths,
            use_case(project_id),
            talk_id=body.talk,
            question=body.question,
            about=about,
            model=body.model,
            max_usd=body.max_usd,
            writer=writer_of(trainer.name),
            trainer=trainer.name,
            should_stop=quit_event.is_set,
        )

    @app.get("/api/projects/{project_id}/advice/{turn_id}")
    def read_advice(project_id: str, turn_id: str, connection: Database) -> dict:
        project = use_case(project_id)
        return advice.read(connection, project, turn_id, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/talk/files")
    def give_files(project_id: str, body: FilesForSaphira, connection: Database) -> dict:
        project = use_case(project_id)
        return saphira.add_files(connection, paths, project, talk_id=body.talk, drop_id=body.drop)

    @app.post("/api/projects/{project_id}/talk/stop")
    def stop_saphira(project_id: str, _: Body, connection: Database) -> dict:
        saphira.stop(connection, use_case(project_id).id)
        return {"ok": True}
