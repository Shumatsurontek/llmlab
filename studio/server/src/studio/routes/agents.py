"""Models that talk together."""

from __future__ import annotations

import asyncio
import json
import threading
import time

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from studio import limits as bounds
from studio.config import Paths
from studio.db import session
from studio.routes.bodies import (
    AgentChange,
    AgentNamed,
    Body,
    ChangeNumber,
    Database,
    GroupChange,
    Move,
    NewConversation,
)
from studio.swarms import cast
from studio.swarms import desk as swarm_desk
from studio.swarms import old as old_swarms
from studio.trainer import Trainer


def add(app: FastAPI, paths: Paths, trainer: Trainer, quit_event: threading.Event) -> None:
    @app.get("/api/agents")
    def agents(connection: Database) -> dict:
        return swarm_desk.start_page(connection, paths, trainer)

    @app.post("/api/agents/change")
    def change_agent(body: AgentChange, connection: Database) -> dict:
        everyone = cast.everyone(connection, paths, trainer)
        told = {"name": body.name, "animal": body.animal, "character": body.character}
        cast.change(connection, everyone, body.id, **told)
        return {"ok": True}

    @app.post("/api/agents/forget")
    def forget_agent(body: AgentNamed, connection: Database) -> dict:
        cast.forget(connection, body.id)
        return {"ok": True}

    @app.post("/api/conversations")
    def start_conversation(body: NewConversation, connection: Database) -> dict:
        return {"id": swarm_desk.ask(connection, paths, trainer, **body.model_dump())}

    @app.get("/api/conversations/{name}")
    def conversation(name: str, connection: Database) -> dict:
        return swarm_desk.read(connection, name)

    @app.get("/api/conversations/{name}/stream")
    async def conversation_stream(name: str, request: Request, after: int = -1):
        """Each message as it comes, and every change of state. It only reads: closing it changes nothing."""
        resumed = request.headers.get("last-event-id")
        start_at = max(after, int(resumed)) if resumed and resumed.isdigit() else after

        async def lines():
            cursor, opened, quiet_since, known = start_at, time.monotonic(), time.monotonic(), None
            with session(paths.database) as connection:
                yield "retry: 1000\n\n"
                while time.monotonic() - opened < bounds.STREAM_MAX_SECONDS and not quit_event.is_set():
                    told = swarm_desk.news(connection, name, cursor)
                    if told != known:
                        known, quiet_since = told, time.monotonic()
                        cursor = max([cursor, *(one["place"] for one in told["messages"])])
                        yield f"id: {cursor}\ndata: {json.dumps(told, ensure_ascii=False)}\n\n"
                    if time.monotonic() - quiet_since > bounds.STREAM_HEARTBEAT_SECONDS:
                        quiet_since = time.monotonic()
                        yield "event: beat\ndata: {}\n\n"
                    await asyncio.sleep(bounds.STREAM_POLL_SECONDS)

        with session(paths.database) as connection:
            swarm_desk.state(connection, name)
        return StreamingResponse(
            lines(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    @app.post("/api/conversations/{name}/pause")
    def pause_conversation(name: str, _: Body, connection: Database) -> dict:
        swarm_desk.pause(connection, name)
        return {"ok": True}

    @app.post("/api/conversations/{name}/change")
    def change_conversation(name: str, body: GroupChange, connection: Database) -> dict:
        swarm_desk.change(connection, paths, trainer, name, **body.model_dump())
        return {"ok": True}

    @app.post("/api/conversations/{name}/undo")
    def undo_group_change(name: str, body: ChangeNumber, connection: Database) -> dict:
        swarm_desk.undo(connection, name, body.number)
        return {"ok": True}

    @app.post("/api/conversations/{name}/move")
    def move_agent(name: str, body: Move, connection: Database) -> dict:
        swarm_desk.move(connection, name, body.agent, body.place)
        return {"ok": True}

    @app.post("/api/conversations/{name}/stop")
    def stop_conversation(name: str, _: Body, connection: Database) -> dict:
        swarm_desk.stop(connection, name)
        return {"ok": True}

    @app.post("/api/conversations/{name}/go-on")
    def go_on_with_conversation(name: str, _: Body, connection: Database) -> dict:
        swarm_desk.go_on(connection, trainer, name)
        return {"ok": True}

    @app.get("/api/swarms/{name}")
    def old_swarm(name: str, connection: Database) -> dict:
        return old_swarms.read(connection, name)
