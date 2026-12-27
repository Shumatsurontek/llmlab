"""The judge of a use case, and the check of its rules."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from fastapi import FastAPI

from studio.config import Paths
from studio.errors import StudioError
from studio.judging import desk as judge_desk
from studio.projects import Project
from studio.routes.bodies import Body, Database, Opinion, Rules
from studio.trainer import Trainer


def add(app: FastAPI, paths: Paths, trainer: Trainer, use_case: Callable[[str], Project]) -> None:
    def ruled(project_id: str) -> Project:
        project = use_case(project_id)
        if not project.ruled:
            raise StudioError("Code scores this use case, so it has no judge to check")
        return project

    def judge_page(connection: sqlite3.Connection, project_id: str) -> dict:
        return judge_desk.read(connection, paths, trainer, ruled(project_id))

    @app.get("/api/projects/{project_id}/judge")
    def read_judge(project_id: str, connection: Database) -> dict:
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/read")
    def judge_reads(project_id: str, body: Rules, connection: Database) -> dict:
        judge_desk.read_answers(connection, paths, trainer, ruled(project_id), body.rules)
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/answer")
    def judge_opinion(project_id: str, body: Opinion, connection: Database) -> dict:
        judge_desk.answer(connection, paths, ruled(project_id), **body.model_dump())
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/back")
    def judge_back(project_id: str, _: Body, connection: Database) -> dict:
        judge_desk.back(connection, ruled(project_id))
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/more")
    def judge_more(project_id: str, _: Body, connection: Database) -> dict:
        judge_desk.more(connection, ruled(project_id))
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/new")
    def judge_new(project_id: str, _: Body, connection: Database) -> dict:
        judge_desk.new_cards(connection, ruled(project_id))
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/over")
    def judge_over(project_id: str, _: Body, connection: Database) -> dict:
        judge_desk.start_over(connection, ruled(project_id))
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/stop")
    def judge_stop(project_id: str, _: Body, connection: Database) -> dict:
        judge_desk.stop(connection, ruled(project_id))
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/use")
    def judge_use(project_id: str, _: Body, connection: Database) -> dict:
        judge_desk.use(connection, paths, trainer, ruled(project_id), None)
        return judge_page(connection, project_id)

    @app.post("/api/projects/{project_id}/judge/rules")
    def judge_rules(project_id: str, body: Rules, connection: Database) -> dict:
        judge_desk.use(connection, paths, trainer, ruled(project_id), body.rules)
        return judge_page(connection, project_id)
