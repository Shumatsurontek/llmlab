"""A run, from its start to its scores."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import ValidationError

from studio import chat, engine, library, together
from studio import limits as bounds
from studio.config import Paths
from studio.db import now, session
from studio.errors import StudioError
from studio.pipeline.figures import metrics
from studio.routes.bodies import (
    Acceptance,
    AskedSettings,
    Body,
    Database,
    ExamplesDecision,
    NewPipeline,
    PriceDecision,
    Question,
)
from studio.settings import Version
from studio.trainer import Trainer

SHOWS_SCORES = ("score", "compare", "propose")


def versions_in_the_address(versions: Annotated[str, Query(max_length=200)] = "") -> tuple[Version, ...]:
    """Written as `lora:0.0002,dora:0.0002`."""
    try:
        return tuple(
            Version(**dict(zip(("method", "learning_rate"), one.split(":"), strict=False)))
            for one in filter(None, versions.split(","))
        )
    except ValidationError as error:
        raise RequestValidationError(error.errors()) from error


AskedVersions = Annotated[tuple[Version, ...], Depends(versions_in_the_address)]


def add(
    app: FastAPI,
    paths: Paths,
    trainer: Trainer,
    quit_event: threading.Event,
    in_loop: Callable,
    owner: Callable,
) -> None:
    @app.post("/api/pipelines")
    def start(body: NewPipeline, connection: Database) -> dict:
        fields = {**body.model_dump(), "settings": body.settings, "versions": tuple(body.versions)}
        return {
            "id": engine.create(
                connection, paths, project_id=fields.pop("project"), trainer=trainer.name, **fields
            )
        }

    @app.get("/api/pipelines/{pipeline_id}")
    def pipeline(pipeline_id: str, connection: Database) -> dict:
        found, project = engine.get(connection, pipeline_id), owner(connection, pipeline_id)
        last = connection.execute(
            "SELECT COALESCE(MAX(seq), 0) AS seq FROM events WHERE pipeline_id = ?", (pipeline_id,)
        ).fetchone()["seq"]
        unconfirmed = connection.execute(
            "SELECT COUNT(*) AS n FROM ledger WHERE pipeline_id = ? AND state = 'unconfirmed'", (pipeline_id,)
        ).fetchone()["n"]
        hidden = pipeline_id in library.undecided(connection)
        return {
            **found,
            "steps": [
                {
                    **step,
                    "corrections": library.corrections(connection, paths, project, pipeline_id, step["loop"]),
                }
                if step["name"] == "propose" and step["status"] == "done"
                else {**step, "outputs": {}}
                if step["name"] in SHOWS_SCORES and hidden
                else step
                for step in engine.steps_of(connection, pipeline_id)
            ],
            "last_seq": last,
            "gpu_unconfirmed": unconfirmed > 0,
            "held_by": engine.held_by(connection, pipeline_id),
            "next_version": engine.next_version(connection, paths, found),
            "group": together.group_of(connection, pipeline_id),
            "kept": together.is_kept(connection, pipeline_id),
        }

    def page(connection: sqlite3.Connection, pipeline_id: str, after: int) -> list[dict]:
        rows = connection.execute(
            "SELECT * FROM events WHERE pipeline_id = ? AND seq > ? ORDER BY seq LIMIT ?",
            (pipeline_id, after, bounds.MAX_EVENTS_PER_PAGE),
        ).fetchall()
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    @app.get("/api/pipelines/{pipeline_id}/events")
    def events(pipeline_id: str, connection: Database, after: int = 0) -> dict:
        found = page(connection, pipeline_id, after)
        return {"events": found, "more": len(found) == bounds.MAX_EVENTS_PER_PAGE}

    @app.get("/api/pipelines/{pipeline_id}/stream")
    async def stream(pipeline_id: str, request: Request, after: int = 0):
        resumed = request.headers.get("last-event-id")
        start_at = max(after, int(resumed)) if resumed and resumed.isdigit() else after

        async def lines():
            cursor, opened, quiet_since = start_at, time.monotonic(), time.monotonic()
            with session(paths.database) as connection:
                yield "retry: 1000\n\n"
                while time.monotonic() - opened < bounds.STREAM_MAX_SECONDS and not quit_event.is_set():
                    for event in page(connection, pipeline_id, cursor):
                        cursor, quiet_since = event["seq"], time.monotonic()
                        yield f"id: {cursor}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
                    if time.monotonic() - quiet_since > bounds.STREAM_HEARTBEAT_SECONDS:
                        quiet_since = time.monotonic()
                        yield "event: beat\ndata: {}\n\n"
                    await asyncio.sleep(bounds.STREAM_POLL_SECONDS)

        return StreamingResponse(
            lines(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.post("/api/pipelines/{pipeline_id}/approve")
    def approve(pipeline_id: str, body: ExamplesDecision, connection: Database) -> dict:
        engine.decide(connection, paths, trainer, pipeline_id, "approve", {"by": body.by, "at": now()})
        return {"ok": True}

    @app.get("/api/pipelines/{pipeline_id}/price")
    def preview(
        pipeline_id: str, connection: Database, settings: AskedSettings, versions: AskedVersions
    ) -> dict:
        return engine.preview(connection, paths, trainer, pipeline_id, settings, versions)

    @app.post("/api/pipelines/{pipeline_id}/price")
    def approve_price(pipeline_id: str, body: PriceDecision, connection: Database) -> dict:
        engine.decide(connection, paths, trainer, pipeline_id, "price", {**body.model_dump(), "at": now()})
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/stop")
    def stop(pipeline_id: str, connection: Database) -> dict:
        return engine.stop(connection, trainer, pipeline_id)

    @app.get("/api/side-by-side/{group_id}")
    def side_by_side(group_id: str, connection: Database) -> dict:
        return together.page(connection, paths, group_id)

    @app.post("/api/side-by-side/{group_id}/stop")
    def stop_all(group_id: str, _: Body, connection: Database) -> dict:
        return engine.stop_together(connection, trainer, group_id)

    @app.post("/api/side-by-side/{group_id}/ordinary")
    def make_ordinary(group_id: str, _: Body, connection: Database) -> dict:
        return {"id": together.make_ordinary(connection, group_id)}

    @app.post("/api/pipelines/{pipeline_id}/resume")
    def resume(pipeline_id: str, connection: Database) -> dict:
        engine.resume(connection, paths, trainer, pipeline_id)
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/finish")
    def make_a_version(pipeline_id: str, connection: Database) -> dict:
        engine.make_a_version(connection, paths, trainer, pipeline_id)
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/accept")
    def accept(pipeline_id: str, body: Acceptance, connection: Database) -> dict:
        engine.accept(
            connection, paths, pipeline_id, claude_usd=body.claude_usd, new_examples=body.new_examples
        )
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/tests")
    def score_on_tests(pipeline_id: str, _: Body, connection: Database) -> dict:
        engine.score_on_tests(connection, paths, pipeline_id)
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/chat")
    def ask(pipeline_id: str, body: Question, connection: Database) -> dict:
        context = in_loop(connection, pipeline_id, "export", body.loop)
        return chat.ask(context, variant=body.variant, question=body.question)

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/model.gguf")
    def model_file(pipeline_id: str, loop: int, connection: Database):
        exported = in_loop(connection, pipeline_id, "export", loop).outputs("export")
        if not exported:
            raise StudioError("This version has no model file")
        return FileResponse(exported["path"], filename=f"{pipeline_id}-{loop}.gguf")

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/metrics")
    def curve(pipeline_id: str, loop: int, connection: Database) -> dict:
        return {"metrics": metrics(connection, pipeline_id, loop)}

    @app.get("/api/measurements/{key}")
    def measurement(key: str, connection: Database) -> dict:
        return library.measurement(connection, paths, key)

    @app.get("/api/measurements/{key}/against/{other}")
    def against(key: str, other: str, connection: Database) -> dict:
        return library.against(connection, key, other)
