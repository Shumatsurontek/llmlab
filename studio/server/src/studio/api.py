"""The studio's addresses, in their order. Another website can't reach them."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from studio import chat, engine, ledger, longer, prompt_check, saphira
from studio.benchmarks.kept import Kept
from studio.changes import desk as change_desk
from studio.config import Paths
from studio.db import initialise, session
from studio.drafts import desk
from studio.errors import Refused, StudioError
from studio.projects import Project, load_project
from studio.rescore import bring_up_to_date
from studio.routes.agents import add as add_agents
from studio.routes.bodies import FILE_COLUMNS, TRACE_FILES
from studio.routes.drafts import add as add_drafts
from studio.routes.examples import add as add_examples
from studio.routes.games import add as add_games
from studio.routes.home import add as add_home
from studio.routes.imports import add as add_imports
from studio.routes.judge import add as add_judge
from studio.routes.runs import add as add_runs
from studio.routes.saphira import add as add_saphira
from studio.routes.versions import add as add_versions
from studio.traces.formats import ColumnsUnsure, NotWhole
from studio.trainer import Trainer

LOCAL_NAMES = ("127.0.0.1", "localhost")
SAFE_METHODS = ("GET", "HEAD")
QUIT_SECONDS = 10


def _foreign(request: Request) -> str | None:
    """Another website must not be able to spend money through this local server."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    if host not in LOCAL_NAMES:
        return "unknown host"
    if request.method in SAFE_METHODS:
        return None
    if request.headers.get("origin") != f"http://{request.headers['host']}":
        return "unknown origin"
    expected = (
        "application/octet-stream" if request.url.path in (TRACE_FILES, FILE_COLUMNS) else "application/json"
    )
    if not (request.headers.get("content-type") or "").startswith(expected):
        return f"expected {expected}"
    return None


def create_app(paths: Paths, trainer: Trainer, web: Path | None, *, with_worker: bool) -> FastAPI:
    initialise(paths.database)
    with session(paths.database) as connection:
        ledger.close_lost_questions(connection)
        saphira.close_lost(connection)
        desk.close_lost(connection)
        change_desk.close_lost(connection)
        longer.finish_moves(connection, paths)
        bring_up_to_date(connection, paths.projects, paths.own_projects)
    quit_event, health, kept = threading.Event(), engine.Health(), Kept(paths, trainer)
    drafting: dict[str, threading.Thread] = {}

    def start_drafting(work: desk.Work | change_desk.Work) -> None:
        """Claude works on one draft and on one change at a time: the ledger refuses a second one."""
        kind, task = (
            ("draft", desk.carry_out) if isinstance(work, desk.Work) else ("change", change_desk.read)
        )
        drafting[kind] = threading.Thread(target=task, args=(paths, work, quit_event.is_set))
        drafting[kind].start()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if with_worker:
            threading.Thread(
                target=engine.work, args=(paths, trainer, quit_event, health), daemon=True
            ).start()
            threading.Thread(target=prompt_check.follow_the_rules, args=(paths, trainer), daemon=True).start()
        yield
        quit_event.set()
        for job in drafting.values():
            await run_in_threadpool(job.join, QUIT_SECONDS)
        await run_in_threadpool(chat.POOL.close)
        await run_in_threadpool(kept.close)

    app = FastAPI(title="Studio", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    app.state.paths = paths

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        problem = _foreign(request)
        if problem is not None:
            return JSONResponse({"error": f"Refused: {problem}"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(NotWhole)
    async def not_whole(_: Request, error: NotWhole):
        return JSONResponse({"error": str(error), "whole": error.whole}, status_code=400)

    @app.exception_handler(ColumnsUnsure)
    async def columns_unsure(_: Request, error: ColumnsUnsure):
        return JSONResponse({"error": str(error), "columns": True}, status_code=400)

    @app.exception_handler(StudioError)
    async def expected(_: Request, error: StudioError):
        return JSONResponse({"error": str(error)}, status_code=409 if isinstance(error, Refused) else 400)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError):
        first = error.errors()[0]
        return JSONResponse({"error": f"{first['loc'][-1]}: {first['msg']}"}, status_code=422)

    def use_case(project_id: str) -> Project:
        return load_project(paths.holding(project_id), project_id)

    def in_loop(connection: sqlite3.Connection, pipeline_id: str, step: str, loop: int | None = None):
        pipeline = engine.get(connection, pipeline_id)
        if loop is not None:
            if not 1 <= loop <= pipeline["loop"]:
                raise StudioError(f"This run has no version {loop}")
            pipeline = {**pipeline, "loop": loop}
        return engine.context_for(connection, paths, trainer, pipeline, step)

    def owner(connection: sqlite3.Connection, pipeline_id: str) -> Project:
        return use_case(engine.get(connection, pipeline_id)["project"])

    add_home(app, paths, trainer, health, use_case)
    add_runs(app, paths, trainer, quit_event, in_loop, owner)
    add_games(app, paths)
    add_agents(app, paths, trainer, quit_event)
    add_versions(app, paths, trainer, kept, use_case, owner)
    add_judge(app, paths, trainer, use_case)
    add_examples(app, paths, trainer, use_case, start_drafting)
    add_saphira(app, paths, trainer, quit_event, use_case)
    add_imports(app, paths)
    add_drafts(app, paths, trainer, start_drafting)

    if web is not None:
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
