from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from studio import (
    catalogue,
    chat,
    claude_cli,
    engine,
    estimate,
    examples,
    inside,
    ledger,
    library,
    measure,
    saphira,
)
from studio import limits as bounds
from studio.config import Paths
from studio.db import get_setting, initialise, now, session, set_setting, transaction
from studio.errors import Refused, StudioError
from studio.projects import Project, list_projects, load_project
from studio.rescore import bring_up_to_date
from studio.settings import STARTING_SETTINGS, TrainSettings
from studio.steps import CONFIG_DIR_SETTING, STEPS, claude_ceiling, metrics
from studio.traces import drops, names, share, usecase
from studio.traces.formats import CAN_READ, NotWhole
from studio.trainer import Trainer
from studio.writer import WRITERS, writer_of

LOCAL_NAMES = ("127.0.0.1", "localhost")
SAFE_METHODS = ("GET", "HEAD")
TRACE_FILES = "/api/traces/files"
MODAL_BUDGET_PAGE = "https://modal.com/settings/usage"


ClaudeModel = Literal["claude-sonnet-5-6", "claude-haiku-5-5", "claude-opus-5-6"]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


def settings_in_the_address(
    epochs: int,
    learning_rate: float,
    lora_rank: int,
    batch_size: int,
    gpu: str,
    keep: str,
    method: str,
    noise: int,
    seed: int,
) -> TrainSettings:
    try:
        return TrainSettings(
            epochs=epochs,
            learning_rate=learning_rate,
            lora_rank=lora_rank,
            batch_size=batch_size,
            gpu=gpu,
            keep=keep,
            method=method,
            noise=noise,
            seed=seed,
        )
    except ValidationError as error:
        raise RequestValidationError(error.errors()) from error


AskedSettings = Annotated[TrainSettings, Depends(settings_in_the_address)]


class NewPipeline(Body):
    project: str
    model: str
    writer: Literal["claude", "stand-in"]
    new_examples: int
    max_loops: int
    writer_model: ClaudeModel
    pilot_model: ClaudeModel
    claude_ceiling_usd: float
    settings: TrainSettings
    score_tests: bool
    keep_weights: bool
    focus: Annotated[str, Field(max_length=saphira.FOCUS_CHARS)]


class Acceptance(Body):
    claude_usd: float
    new_examples: int


class ExamplesDecision(Body):
    by: Literal["person", "checks"]


class PriceDecision(Body):
    settings: TrainSettings
    approved_usd: float


class ExampleEdit(Body):
    writer: Literal["claude", "stand-in"]
    question: str | None
    answer: str | None
    status: Literal["pending", "approved", "rejected"] | None


class Import(Body):
    text: Annotated[str, Field(max_length=bounds.MAX_IMPORT_BYTES)]


class Question(Body):
    loop: int
    variant: str
    question: str


class About(Body):
    """The page that is open beside the question."""

    page: Literal[
        "home",
        "data",
        "training",
        "answers",
        "benchmark",
        "models",
        "inside",
        "settings",
        "saphira",
        "traces",
    ]
    version: int | None
    in_training: bool


class AskSaphira(Body):
    talk: str | None
    question: Annotated[str, Field(max_length=bounds.MAX_QUESTION_CHARS)]
    about: About | None
    model: ClaudeModel
    max_usd: float


class Word(Body):
    word: Annotated[str, Field(max_length=200)]


class Shares(Body):
    """What to learn from an import, and how much of it is the test."""

    rated: Literal[share.RATINGS]
    answers: Literal[share.ANSWERS]
    test: Annotated[int, Field(ge=1, le=bounds.MAX_CONVERSATIONS)]
    kind: Literal["calls", "text"] | None


class SharesAsked(Shares):
    system: Annotated[str, Field(max_length=usecase.MOST_PROMPT_CHARS)]


class NewUseCase(Shares):
    name: Annotated[str, Field(max_length=200)]
    goal: Annotated[str, Field(max_length=usecase.MOST_PROMPT_CHARS)]
    training_prompt: Annotated[str, Field(max_length=usecase.MOST_PROMPT_CHARS)]


class ClaudeSettings(Body):
    config_dir: Annotated[str, Field(max_length=500)]


def _foreign(request: Request) -> str | None:
    """Another website must not be able to spend money through this local server."""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    if host not in LOCAL_NAMES:
        return "unknown host"
    if request.method in SAFE_METHODS:
        return None
    if request.headers.get("origin") != f"http://{request.headers['host']}":
        return "unknown origin"
    expected = "application/octet-stream" if request.url.path == TRACE_FILES else "application/json"
    if not (request.headers.get("content-type") or "").startswith(expected):
        return f"expected {expected}"
    return None


def database(request: Request) -> Iterator[sqlite3.Connection]:
    with session(request.app.state.paths.database) as connection:
        yield connection


Database = Annotated[sqlite3.Connection, Depends(database)]


def create_app(paths: Paths, trainer: Trainer, web: Path | None, *, with_worker: bool) -> FastAPI:
    initialise(paths.database)
    with session(paths.database) as connection:
        ledger.close_lost_questions(connection)
        saphira.close_lost(connection)
        bring_up_to_date(connection, paths.projects, paths.own_projects)
    quit_event, health = threading.Event(), engine.Health()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if with_worker:
            threading.Thread(
                target=engine.work, args=(paths, trainer, quit_event, health), daemon=True
            ).start()
        yield
        quit_event.set()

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

    @app.exception_handler(StudioError)
    async def expected(_: Request, error: StudioError):
        return JSONResponse({"error": str(error)}, status_code=409 if isinstance(error, Refused) else 400)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError):
        first = error.errors()[0]
        return JSONResponse({"error": f"{first['loc'][-1]}: {first['msg']}"}, status_code=422)

    def in_loop(connection: sqlite3.Connection, pipeline_id: str, step: str, loop: int | None = None):
        pipeline = engine.get(connection, pipeline_id)
        if loop is not None:
            if not 1 <= loop <= pipeline["loop"]:
                raise StudioError(f"This run has no version {loop}")
            pipeline = {**pipeline, "loop": loop}
        return engine.context_for(connection, paths, trainer, pipeline, step)

    @app.get("/api/studio")
    def studio(connection: Database) -> dict:
        earlier = estimate.past(connection)
        spent, held = ledger.committed(connection, "fake" if trainer.name == "fake" else "modal")
        rows = connection.execute("SELECT * FROM pipelines ORDER BY created_at DESC LIMIT 50").fetchall()
        projects = list_projects(paths.projects, paths.own_projects)
        writer = writer_of(trainer.name)
        account = "claude" if writer == "claude" else "stand-in"
        claude_spent, _ = ledger.committed(connection, account)
        return {
            "trainer": trainer.name,
            "steps": [
                {"name": s.name, "title": s.title, "place": s.place, "waits_for_you": s.waits_for_you}
                for s in STEPS
            ],
            "projects": [
                {
                    "id": p.id,
                    "name": p.name,
                    "goal": p.goal,
                    "tests": [
                        {"id": t.id, "name": t.name, "note": t.note, "questions": len(t.rows)}
                        for t in p.tests
                    ],
                    "main_test": p.main_test,
                    "judge": measure.reader_name(p),
                    "form": p.form.name,
                    "judged": p.judged,
                    "stays_here": p.stays_here,
                    "variants": p.labels | {measure.TRAINED: measure.TRAINED_LABEL},
                    "default_examples": p.default_examples,
                    "metrics": p.metric_labels,
                    "main_metric": p.main_metric,
                    "starters": len(p.starters),
                    "waiting": {
                        writer: len(examples.pool(connection, p.id, writer=writer, status="pending"))
                        for writer in WRITERS
                    },
                    "languages": p.languages,
                    "topics": p.topic_labels,
                    "approved": {
                        writer: len(examples.pool(connection, p.id, writer=writer, status="approved"))
                        for writer in WRITERS
                    },
                }
                for p in projects
            ],
            "models": [
                {
                    **entry,
                    "estimates": estimate.typical(
                        earlier, model=entry["id"], examples=projects[0].default_examples
                    ),
                }
                for entry in catalogue.as_dicts(catalogue.MODELS)
            ],
            "gpus": catalogue.as_dicts(catalogue.GPUS),
            "methods": [
                {key: value for key, value in entry.items() if key not in ("time", "memory_gb")}
                for entry in catalogue.as_dicts(catalogue.METHODS)
            ],
            "default_model": catalogue.DEFAULT_MODEL,
            "starting_settings": STARTING_SETTINGS.model_dump(),
            "claude_models": claude_cli.MODELS,
            "writer": writer,
            "claude": {
                "limit_usd": bounds.CLAUDE_LIMIT_USD,
                "spent_usd": claude_spent,
                "left_usd": ledger.claude_left(connection, account),
                "ask_usd": saphira.ceilings(writer),
                "question_chars": bounds.MAX_QUESTION_CHARS,
                "looks": bounds.SAPHIRA_LOOKS,
                "calls": bounds.SAPHIRA_CALLS,
            },
            "trouble": health.trouble,
            "budget": {"limit_usd": bounds.gpu_budget_usd(), "spent_usd": spent, "held_usd": held},
            "limits": {
                "max_loops": bounds.MAX_LOOPS,
                "min_train_examples": bounds.MIN_TRAIN_EXAMPLES,
                "max_new_examples": bounds.CLAUDE_MAX_CALLS_PER_BATCH * bounds.CLAUDE_EXAMPLES_PER_CALL,
                "examples_per_call": bounds.CLAUDE_EXAMPLES_PER_CALL,
                "claude_turns": bounds.CLAUDE_MAX_TURNS,
                "claude_seconds": bounds.CLAUDE_CALL_SECONDS,
                "claude_write_usd": bounds.CLAUDE_WRITE_USD,
                "claude_read_usd": bounds.CLAUDE_READ_USD,
                "proposals": bounds.MAX_PROPOSALS_PER_PROJECT,
            },
            "prices": {
                "checked_on": catalogue.PRICES_CHECKED_ON,
                "source": catalogue.PRICES_SOURCE,
                "budget_page": MODAL_BUDGET_PAGE,
            },
            "pipelines": [
                {
                    **{
                        k: row[k]
                        for k in (
                            "id",
                            "project",
                            "trainer",
                            "writer",
                            "status",
                            "reason",
                            "loop",
                            "max_loops",
                            "created_at",
                        )
                    },
                    "model": json.loads(row["config"])["model"],
                    "method": engine.last_method(connection, row),
                    "score": engine.best_score(connection, row["id"]),
                    "at": engine.at_step(connection, row["id"]),
                }
                for row in rows
            ],
        }

    @app.get("/api/ceiling")
    def ceiling(
        connection: Database,
        project: str,
        new_examples: Annotated[int, Query(ge=0, le=1000)],
        max_loops: Annotated[int, Query(ge=1, le=bounds.MAX_LOOPS)],
        writer: Literal["claude", "stand-in"],
        writer_model: ClaudeModel,
        pilot_model: ClaudeModel,
    ) -> dict:
        known = sum(
            row["status"] != "rejected"
            for row in examples.pool(connection, project, writer=writer, status=None)
        )
        earlier = estimate.past(connection)
        learned = round((known + new_examples) * (1 - 1 / bounds.VALIDATION_ONE_IN))
        most = claude_ceiling(
            new_examples=new_examples,
            max_loops=max_loops,
            writer=writer,
            writer_model=writer_model,
            pilot_model=pilot_model,
            waiting=examples.unchecked(connection, project, writer=writer),
        )
        return {
            "estimates": {
                entry.id: estimate.typical(earlier, model=entry.id, examples=learned)
                for entry in catalogue.MODELS
            },
            "claude_ceiling_usd": most,
            "refusal": ledger.claude_refusal(
                connection, account="claude" if writer == "claude" else "stand-in", worst_usd=most
            ),
        }

    @app.post("/api/pipelines")
    def start(body: NewPipeline, connection: Database) -> dict:
        fields = {**body.model_dump(), "settings": body.settings}
        return {
            "id": engine.create(
                connection, paths, project_id=fields.pop("project"), trainer=trainer.name, **fields
            )
        }

    @app.get("/api/pipelines/{pipeline_id}")
    def pipeline(pipeline_id: str, connection: Database) -> dict:
        found = engine.get(connection, pipeline_id)
        last = connection.execute(
            "SELECT COALESCE(MAX(seq), 0) AS seq FROM events WHERE pipeline_id = ?", (pipeline_id,)
        ).fetchone()["seq"]
        unconfirmed = connection.execute(
            "SELECT COUNT(*) AS n FROM ledger WHERE pipeline_id = ? AND state = 'unconfirmed'", (pipeline_id,)
        ).fetchone()["n"]
        return {
            **found,
            "steps": [
                {**step, "corrections": library.corrections(connection, paths, pipeline_id, step["loop"])}
                if step["name"] == "propose" and step["status"] == "done"
                else step
                for step in engine.steps_of(connection, pipeline_id)
            ],
            "last_seq": last,
            "gpu_unconfirmed": unconfirmed > 0,
            "next_version": engine.next_version(connection, found),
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
    def preview(pipeline_id: str, connection: Database, settings: AskedSettings) -> dict:
        return engine.preview(connection, paths, trainer, pipeline_id, settings)

    @app.post("/api/pipelines/{pipeline_id}/price")
    def approve_price(pipeline_id: str, body: PriceDecision, connection: Database) -> dict:
        engine.decide(connection, paths, trainer, pipeline_id, "price", {**body.model_dump(), "at": now()})
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/stop")
    def stop(pipeline_id: str, connection: Database) -> dict:
        return engine.stop(connection, trainer, pipeline_id)

    @app.post("/api/pipelines/{pipeline_id}/resume")
    def resume(pipeline_id: str, connection: Database) -> dict:
        engine.resume(connection, trainer, pipeline_id)
        return {"ok": True}

    @app.post("/api/pipelines/{pipeline_id}/accept")
    def accept(pipeline_id: str, body: Acceptance, connection: Database) -> dict:
        engine.accept(connection, pipeline_id, claude_usd=body.claude_usd, new_examples=body.new_examples)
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

    @app.get("/api/projects/{project_id}/benchmark")
    def benchmark(project_id: str, connection: Database) -> dict:
        return library.benchmark(connection, paths, load_project(paths.holding(project_id), project_id))

    @app.get("/api/projects/{project_id}/models")
    def models(project_id: str, connection: Database) -> dict:
        return {
            "models": library.models(connection, paths, load_project(paths.holding(project_id), project_id))
        }

    @app.get("/api/projects/{project_id}/versions")
    def versions(project_id: str, connection: Database, on: str, data: int | None = None) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return library.versions(connection, paths, project, on=on, data_version=data)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/model/prompt")
    def add_prompt(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        project = load_project(
            paths.holding(engine.get(connection, pipeline_id)["project"]),
            engine.get(connection, pipeline_id)["project"],
        )
        return library.add_prompt(connection, paths, project, pipeline_id, loop)

    def owner(connection: sqlite3.Connection, pipeline_id: str) -> Project:
        name = engine.get(connection, pipeline_id)["project"]
        return load_project(paths.holding(name), name)

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/inside")
    def read_inside(pipeline_id: str, loop: int, connection: Database) -> dict:
        return inside.read(connection, paths, owner(connection, pipeline_id), pipeline_id, loop)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/inside")
    def measure_inside(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        inside.ask(connection, paths, trainer, owner(connection, pipeline_id), pipeline_id, loop)
        return inside.read(connection, paths, owner(connection, pipeline_id), pipeline_id, loop)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/inside/stop")
    def stop_inside(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        inside.stop(connection, paths, owner(connection, pipeline_id), pipeline_id, loop)
        return inside.read(connection, paths, owner(connection, pipeline_id), pipeline_id, loop)

    @app.delete("/api/pipelines/{pipeline_id}/loops/{loop}/model")
    def delete_model(pipeline_id: str, loop: int, connection: Database) -> dict:
        engine.get(connection, pipeline_id)
        return library.delete_model(connection, paths, pipeline_id, loop)

    @app.get("/api/projects/{project_id}/data")
    def data(project_id: str, connection: Database) -> dict:
        return library.data(connection, load_project(paths.holding(project_id), project_id))

    @app.get("/api/projects/{project_id}/data/{version}")
    def data_version(project_id: str, version: int, connection: Database) -> dict:
        return library.data_version(connection, load_project(paths.holding(project_id), project_id), version)

    @app.get("/api/projects/{project_id}/examples")
    def list_examples(project_id: str, writer: Literal["claude", "stand-in"], connection: Database) -> dict:
        rows = examples.pool(
            connection, load_project(paths.holding(project_id), project_id).id, writer=writer, status=None
        )
        batches = connection.execute(
            """SELECT id, writer, model, prompt, calls, received, cost_usd, created_at FROM batches
               WHERE project = ? ORDER BY created_at DESC""",
            (project_id,),
        ).fetchall()
        return {"examples": rows, "batches": [dict(row) for row in batches]}

    @app.patch("/api/projects/{project_id}/examples/{example_id}")
    def edit_example(project_id: str, example_id: int, body: ExampleEdit, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return examples.edit(connection, project, example_id, **body.model_dump())

    @app.post("/api/projects/{project_id}/import")
    def import_examples(project_id: str, body: Import, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        rows = examples.parse_import(body.text)
        with transaction(connection):
            batch = f"import-{now()}"
            connection.execute(
                "INSERT INTO batches VALUES (?, ?, NULL, NULL, 'import', '', '', 0, ?, 0, ?)",
                (batch, project.id, len(rows), now()),
            )
            examples.add(connection, project.id, batch_id=batch, source="import", rows=rows)
            return {"added": len(rows), **examples.recheck(connection, project, writer="claude")}

    @app.post("/api/projects/{project_id}/starters")
    def add_starters(project_id: str, _: Body, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return examples.add_starters(connection, project, writer=writer_of(trainer.name))

    @app.get("/api/projects/{project_id}/talk")
    def read_talk(project_id: str, connection: Database, talk: str | None = None) -> dict:
        return saphira.talk(connection, load_project(paths.holding(project_id), project_id).id, talk)

    @app.post("/api/projects/{project_id}/talk")
    def ask_saphira(project_id: str, body: AskSaphira, connection: Database) -> dict:
        about = body.about.model_dump(exclude_none=True) if body.about else {}
        return saphira.ask(
            connection,
            paths,
            load_project(paths.holding(project_id), project_id),
            talk_id=body.talk,
            question=body.question,
            about=about,
            model=body.model,
            max_usd=body.max_usd,
            writer=writer_of(trainer.name),
            trainer=trainer.name,
            should_stop=quit_event.is_set,
        )

    @app.post("/api/projects/{project_id}/talk/stop")
    def stop_saphira(project_id: str, _: Body, connection: Database) -> dict:
        saphira.stop(connection, load_project(paths.holding(project_id), project_id).id)
        return {"ok": True}

    @app.get("/api/traces")
    def list_traces(connection: Database) -> dict:
        return {"imports": drops.listed(connection), "can_read": CAN_READ, "names_masked": names.available()}

    @app.post(TRACE_FILES)
    async def add_traces(
        request: Request, name: str, whole_lines_only: bool, into: str | None = None
    ) -> dict:
        """The file is the body. It is read, then deleted: only its conversations are kept."""
        with tempfile.TemporaryDirectory(dir=paths.home, prefix="reading-") as folder:
            held, size = Path(folder) / f"file{Path(name).suffix.casefold()[:12]}", 0
            with held.open("wb") as out:
                async for part in request.stream():
                    size += len(part)
                    if size > bounds.MAX_TRACE_FILE_BYTES:
                        most = bounds.MAX_TRACE_FILE_BYTES // 1_000_000
                        raise Refused(f"{name[:80]} is over {most} MB. Export fewer days at a time.")
                    out.write(part)

            def read() -> dict:
                with session(paths.database) as connection:
                    return drops.add_file(
                        connection, paths, held, name[:200], drop_id=into, only_whole=whole_lines_only
                    )

            return await run_in_threadpool(read)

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

    if web is not None:
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
