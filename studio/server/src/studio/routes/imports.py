"""Conversations and datasets that become a use case."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from studio import estimate, hub
from studio import limits as bounds
from studio.benchmarks import results as benchmark_results
from studio.bring import chosen as shelf
from studio.bring import line, own, parts, table, taking, trending
from studio.bring import summary as bringing
from studio.bring.training import Advisor
from studio.config import Paths
from studio.db import session
from studio.errors import Refused, StudioError
from studio.routes.bodies import (
    FILE_COLUMNS,
    TRACE_FILES,
    ColumnsChosen,
    Database,
    DatasetImport,
    DatasetPart,
    DatasetSummary,
    DatasetTicket,
    ImportName,
    NewUseCase,
    OnePlace,
    SharesAsked,
    Ticket,
    Word,
)
from studio.traces import dataset, drops, names, share, shown, usecase
from studio.traces.formats import CAN_READ

InAddress = Annotated[str, Query(max_length=4000)]


def columns_in_the_address(chosen: str) -> dict | None:
    """The body is the file, so the columns come beside it."""
    try:
        return ColumnsChosen.model_validate_json(chosen).model_dump() if chosen else None
    except ValidationError as error:
        raise StudioError("These columns can't be read") from error


def add(app: FastAPI, paths: Paths) -> None:
    @app.get("/api/traces")
    def list_traces(connection: Database) -> dict:
        return {"imports": drops.listed(connection), "can_read": CAN_READ, "names_masked": names.available()}

    async def with_the_file(request: Request, name: str, use: Callable[[Path], dict]) -> dict:
        """The file is the body. It is used once, then deleted."""
        with tempfile.TemporaryDirectory(dir=paths.home, prefix="reading-") as folder:
            held, size = Path(folder) / f"file{Path(name).suffix.casefold()[:12]}", 0
            with held.open("wb") as out:
                async for part in request.stream():
                    size += len(part)
                    if size > bounds.MAX_TRACE_FILE_BYTES:
                        most = bounds.MAX_TRACE_FILE_BYTES // 1_000_000
                        raise Refused(f"{name[:80]} is over {most} MB. Export fewer days at a time.")
                    out.write(part)
            return await run_in_threadpool(use, held)

    @app.post(TRACE_FILES)
    async def add_traces(
        request: Request, name: str, whole_lines_only: bool, into: str | None = None, chosen: InAddress = ""
    ) -> dict:
        """Only the conversations of the file are kept."""
        asked = {"drop_id": into, "only_whole": whole_lines_only, "chosen": columns_in_the_address(chosen)}

        def read(held: Path) -> dict:
            with session(paths.database) as connection:
                return drops.add_file(connection, paths, held, name[:200], **asked)

        return await with_the_file(request, name, read)

    @app.post(FILE_COLUMNS)
    async def columns_of_file(
        request: Request, name: str, whole_lines_only: bool, chosen: InAddress = ""
    ) -> dict:
        """What these columns would teach. Nothing of the file is kept."""
        asked = {"only_whole": whole_lines_only, "chosen": columns_in_the_address(chosen)}
        return await with_the_file(request, name, lambda held: table.of(held, name[:200], **asked))

    @app.get("/api/traces/{drop_id}")
    def read_traces(drop_id: str, connection: Database) -> dict:
        return drops.report(connection, paths, drop_id)

    @app.get("/api/traces/{drop_id}/conversations")
    def list_conversations(
        drop_id: str, connection: Database, group: Literal[share.GROUPS], after: Annotated[int, Query(ge=0)]
    ) -> dict:
        drops.known(connection, drop_id)
        return drops.page(paths, drop_id, group=group, after=after)

    @app.get("/api/traces/{drop_id}/conversation")
    def read_conversation(drop_id: str, id: str, connection: Database) -> dict:
        drops.known(connection, drop_id)
        return drops.conversation(paths, drop_id, id)

    @app.post("/api/traces/{drop_id}/words")
    def mask_word(drop_id: str, body: Word, connection: Database) -> dict:
        return drops.hide(connection, paths, drop_id, body.word)

    @app.post("/api/traces/{drop_id}/reveal")
    def reveal_one_name(drop_id: str, body: OnePlace, connection: Database, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return shown.reveal(connection, paths, drop_id, **body.model_dump())

    @app.post("/api/traces/{drop_id}/shown")
    def show_word(drop_id: str, body: Word, connection: Database) -> dict:
        return shown.change(connection, paths, drop_id, body.word, show=True)

    @app.delete("/api/traces/{drop_id}/shown")
    def mask_word_again(drop_id: str, body: Word, connection: Database) -> dict:
        return shown.change(connection, paths, drop_id, body.word, show=False)

    @app.post("/api/traces/{drop_id}/name")
    def name_import(drop_id: str, body: ImportName, connection: Database) -> dict:
        return {"name": usecase.name_import(connection, paths, drop_id, body.name)}

    @app.get("/api/traces/{drop_id}/summary")
    def import_summary(drop_id: str, connection: Database) -> dict:
        return own.of(connection, paths, drop_id)

    @app.post("/api/traces/{drop_id}/plan")
    def plan_use_case(drop_id: str, body: SharesAsked, connection: Database) -> dict:
        drops.known(connection, drop_id)
        return usecase.plan(paths, drop_id, **body.model_dump())

    @app.post("/api/traces/{drop_id}/use-case")
    def create_use_case(drop_id: str, body: NewUseCase, connection: Database) -> dict:
        drops.known(connection, drop_id)
        return usecase.create(connection, paths, drop_id, **body.model_dump())

    @app.delete("/api/traces/{drop_id}")
    def delete_traces(drop_id: str, connection: Database) -> dict:
        drops.delete(connection, paths, drop_id)
        return {"ok": True}

    @app.get("/api/datasets")
    def find_datasets(text: Annotated[str, Query(max_length=200)]) -> dict:
        return hub.search(text)

    @app.get("/api/datasets/chosen")
    def chosen_datasets() -> dict:
        return shelf.listed()

    @app.get("/api/datasets/trending")
    def trending_datasets() -> dict:
        return trending.held(paths)

    @app.post("/api/datasets/trending")
    def read_trending_datasets() -> dict:
        return trending.read(paths)

    @app.post("/api/datasets/summary")
    def dataset_summary(body: DatasetSummary, connection: Database) -> dict:
        advisor = Advisor(earlier=estimate.past(connection), take=body.take)
        page = bringing.of(paths, **body.model_dump(exclude={"take"}), advisor=advisor)
        return {**page, "already": benchmark_results.untrained(connection, paths, page["about"]["id"])}

    @app.post("/api/datasets/parts")
    def dataset_parts(body: DatasetPart) -> dict:
        return parts.of(body.dataset, body.config, body.split)

    @app.post("/api/datasets/import")
    def import_dataset(body: DatasetImport, connection: Database) -> dict:
        asked = body.model_dump(exclude={"ticket"})
        if not body.ticket:
            return dataset.bring(connection, paths, **asked)
        with taking.followed(body.ticket):
            return dataset.bring(connection, paths, **asked, before_keeping=taking.check)

    @app.get("/api/datasets/taking")
    def dataset_taking(ticket: Ticket) -> dict:
        return taking.look(ticket)

    @app.post("/api/datasets/taking/stop")
    def stop_taking(body: DatasetTicket) -> dict:
        taking.stop(body.ticket)
        return {"ok": True}

    @app.get("/api/datasets/line")
    def dataset_line(dataset: Annotated[str, Query(max_length=300)], language: Ticket = "") -> dict:
        return line.of(paths, dataset, language)
