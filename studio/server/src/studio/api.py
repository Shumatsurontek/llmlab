from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from studio import (
    activations,
    advice,
    catalogue,
    chat,
    claude_cli,
    engine,
    estimate,
    examples,
    hub,
    inside,
    ledger,
    library,
    measure,
    patience,
    prompt_check,
    saphira,
    together,
)
from studio import limits as bounds
from studio.benchmarks import desk as benchmark_desk
from studio.benchmarks import offered
from studio.benchmarks import results as benchmark_results
from studio.bring import chosen as shelf
from studio.bring import line, own, table, taking
from studio.bring import summary as bringing
from studio.changes import desk as change_desk
from studio.changes.ops import MOST_STEPS, Step
from studio.config import PREVIEW_OFF, Paths, previewing, training_off
from studio.db import get_setting, initialise, now, session, set_setting, transaction
from studio.drafts import desk, idea, make
from studio.errors import Refused, StudioError
from studio.games import desk as games
from studio.judging import desk as judge_desk
from studio.projects import Project, list_projects, load_project
from studio.rescore import bring_up_to_date
from studio.settings import BEFORE_THE_AUTOMATIC_CARD, STARTING_SETTINGS, SentSettings, TrainSettings, Version
from studio.steps import CONFIG_DIR_SETTING, STEPS, claude_uses, metrics
from studio.swarms import cast
from studio.swarms import desk as swarm_desk
from studio.swarms import old as old_swarms
from studio.swarms.limits import TALK_AGENTS
from studio.traces import dataset, drops, names, share, shown, usecase
from studio.traces.formats import CAN_READ, ColumnsUnsure, NotWhole
from studio.trainer import Trainer
from studio.writer import WRITERS, writer_of

LOCAL_NAMES = ("127.0.0.1", "localhost")
SAFE_METHODS = ("GET", "HEAD")
TRACE_FILES, FILE_COLUMNS = "/api/traces/files", "/api/traces/files/columns"
QUIT_SECONDS = 10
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
    patience: int,
    checks: int,
    most_minutes: int,
    region: str,
    cores: int,
    memory_gb: int,
    auto_card: bool = BEFORE_THE_AUTOMATIC_CARD["auto_card"],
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
            patience=patience,
            checks=checks,
            most_minutes=most_minutes,
            auto_card=auto_card,
            region=region,
            cores=cores,
            memory_gb=memory_gb,
        )
    except ValidationError as error:
        raise RequestValidationError(error.errors()) from error


AskedSettings = Annotated[TrainSettings, Depends(settings_in_the_address)]
SHOWS_SCORES = ("score", "compare", "propose")
Versions = Annotated[list[Version], Field(max_length=len(catalogue.METHODS))]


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


class NewPipeline(Body):
    project: str
    model: str
    writer: Literal["claude", "stand-in"]
    new_examples: int
    max_loops: int
    writer_model: ClaudeModel
    pilot_model: ClaudeModel
    claude_ceiling_usd: float
    settings: SentSettings
    score_tests: bool
    keep_weights: bool
    benchmarks: Annotated[list[Literal[*offered.IDS]], Field(max_length=len(offered.IDS))]
    focus: Annotated[str, Field(max_length=saphira.FOCUS_CHARS)]
    versions: Versions = []


class MoreChecks(Body):
    wanted: Annotated[list[Literal[*offered.IDS]], Field(min_length=1, max_length=len(offered.IDS))]


class NewConversation(Body):
    subject: Annotated[str, Field(max_length=bounds.MAX_CHAT_CHARS)]
    agents: Annotated[list[Annotated[str, Field(max_length=100)]], Field(max_length=TALK_AGENTS)]


class AgentChange(Body):
    id: Annotated[str, Field(max_length=100)]
    name: Annotated[str, Field(max_length=100)]
    animal: Annotated[str, Field(max_length=20)]
    character: Annotated[str, Field(max_length=1000)]


class AgentNamed(Body):
    id: Annotated[str, Field(max_length=100)]


class Acceptance(Body):
    claude_usd: float
    new_examples: int


class ExamplesDecision(Body):
    by: Literal["person", "checks"]


class PriceDecision(Body):
    settings: SentSettings
    approved_usd: float
    versions: Versions = []


class ExampleEdit(Body):
    writer: Literal["claude", "stand-in"]
    question: str | None
    answer: str | None
    status: Literal["pending", "approved", "rejected"] | None


class Rules(Body):
    rules: Annotated[
        list[Annotated[str, Field(max_length=2 * bounds.JUDGE_RULE_CHARS)]], Field(max_length=20)
    ]


class Opinion(Body):
    card: int
    says: Literal["yes", "no", "skip"]
    rule: int | None


class Import(Body):
    text: Annotated[str, Field(max_length=bounds.MAX_IMPORT_BYTES)]


class PromptsAsked(Body):
    model: Annotated[str, Field(max_length=100)]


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
        "activations",
        "settings",
        "saphira",
        "traces",
    ]
    version: int | None
    message: Annotated[str | None, Field(max_length=40)] = None
    in_training: bool


class Reading(Body):
    """One typed message to see inside a version, or an empty text for the suggested ones."""

    message: Annotated[str, Field(max_length=bounds.MAX_QUESTION_CHARS)]


class AskSaphira(Body):
    talk: str | None
    question: Annotated[str, Field(max_length=bounds.MAX_QUESTION_CHARS)]
    about: About | None
    model: ClaudeModel
    max_usd: float


class FilesForSaphira(Body):
    talk: str | None
    drop: Annotated[str, Field(max_length=40)]


ColumnName = Annotated[str, Field(max_length=200)]
DatasetRows = Annotated[int, Field(ge=1, le=bounds.HUB_ROWS)]


class Word(Body):
    word: Annotated[str, Field(max_length=200)]


class OnePlace(Body):
    """Where one masked name is. Never the name itself, nor several."""

    conversation: Annotated[str, Field(min_length=1, max_length=400)]
    message: Annotated[StrictInt, Field(ge=0)]
    piece: Annotated[StrictInt, Field(ge=0)]


class ImportName(Body):
    name: Annotated[str, Field(max_length=60)]


class Shares(Body):
    """What to learn from an import, and how much of it is the test."""

    rated: Literal[share.RATINGS]
    answers: Literal[share.ANSWERS]
    test: Annotated[int, Field(ge=1, le=bounds.MAX_CONVERSATIONS)]
    kind: Literal["calls", "text"] | None
    even: bool = False


class SharesAsked(Shares):
    system: Annotated[str, Field(max_length=usecase.MOST_PROMPT_CHARS)]


class NewUseCase(Shares):
    name: Annotated[str, Field(max_length=200)]
    goal: Annotated[str, Field(max_length=usecase.MOST_PROMPT_CHARS)]
    training_prompt: Annotated[str, Field(max_length=usecase.MOST_PROMPT_CHARS)]


class ColumnsChosen(Body):
    """What each column of a dataset is for. An empty text means none."""

    question: ColumnName
    answer: ColumnName
    more: Annotated[list[ColumnName], Field(max_length=10)]
    choices: ColumnName
    system: ColumnName
    messages: ColumnName


Ticket = Annotated[str, Field(max_length=40)]
InAddress = Annotated[str, Query(max_length=4000)]


def columns_in_the_address(chosen: str) -> dict | None:
    """The body is the file, so the columns come beside it."""
    try:
        return ColumnsChosen.model_validate_json(chosen).model_dump() if chosen else None
    except ValidationError as error:
        raise StudioError("These columns can't be read") from error


class DatasetPart(Body):
    dataset: Annotated[str, Field(max_length=300)]
    config: Annotated[str, Field(max_length=200)]
    split: Annotated[str, Field(max_length=200)]


class DatasetLook(DatasetPart):
    chosen: ColumnsChosen | None
    rows: DatasetRows


class DatasetSummary(DatasetPart):
    """An empty part means the first one. `chosen` names the columns when the person picked them."""

    chosen: ColumnsChosen | None


class DatasetImport(DatasetPart):
    """`labels` are those to keep when there are too many, and `ticket` the name to follow the reading by."""

    chosen: ColumnsChosen
    rows: DatasetRows
    labels: Annotated[list[str], Field(min_length=2, max_length=usecase.MOST_LABELS)] | None = None
    ticket: Ticket = ""


class DatasetTicket(Body):
    ticket: Annotated[str, Field(min_length=1, max_length=40)]


class Sentence(Body):
    sentence: Annotated[str, Field(max_length=bounds.MAX_QUESTION_CHARS)]
    model: ClaudeModel
    max_usd: float
    again: Annotated[str | None, Field(max_length=40)]


class ChangeAsked(Body):
    said: Annotated[str, Field(max_length=bounds.MAX_QUESTION_CHARS)]
    model: ClaudeModel
    max_usd: float


class ChangeByHand(Body):
    steps: Annotated[list[Step], Field(min_length=1, max_length=MOST_STEPS)]


class ChangeAgreed(Body):
    sha: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class DraftAnswers(Body):
    answers: Annotated[
        list[Annotated[str, Field(max_length=idea.ANSWER_CHARS)]], Field(max_length=idea.PAIRS)
    ]


class DraftWords(Body):
    name: Annotated[str, Field(max_length=200)]
    goal: Annotated[str, Field(max_length=bounds.MAX_QUESTION_CHARS)]
    rules: Annotated[list[str], Field(max_length=100)]
    labels: Annotated[list[idea.Label], Field(max_length=usecase.MOST_LABELS)] | None


class DraftRows(Body):
    part: Literal["examples", "test"]
    count: Annotated[int, Field(ge=1, le=bounds.MAX_DRAFT_EXAMPLES)]
    model: ClaudeModel
    max_usd: float


class Correction(Body):
    """The new answer of a test message, or nothing to take the message out."""

    row: int
    answer: Annotated[str | None, Field(max_length=idea.ANSWER_CHARS)]


class OwnMessages(Body):
    text: Annotated[str, Field(max_length=bounds.MAX_IMPORT_BYTES)]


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
    expected = (
        "application/octet-stream" if request.url.path in (TRACE_FILES, FILE_COLUMNS) else "application/json"
    )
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
        desk.close_lost(connection)
        change_desk.close_lost(connection)
        bring_up_to_date(connection, paths.projects, paths.own_projects)
    quit_event, health = threading.Event(), engine.Health()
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
        yield
        quit_event.set()
        for job in drafting.values():
            await run_in_threadpool(job.join, QUIT_SECONDS)
        await run_in_threadpool(chat.POOL.close)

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
        gpu_account = "fake" if trainer.name == "fake" else "modal"
        spent, held = ledger.committed(connection, gpu_account)
        rows = connection.execute("SELECT * FROM pipelines ORDER BY created_at DESC LIMIT 50").fetchall()
        projects = list_projects(paths.projects, paths.own_projects)
        writer = writer_of(trainer.name)
        account = "claude" if writer == "claude" else "stand-in"
        claude_spent, _ = ledger.committed(connection, account)
        hidden = library.undecided(connection)
        return {
            "trainer": trainer.name,
            "preview": previewing(),
            "training_off": training_off(trainer.name),
            "steps": [
                {"name": s.name, "title": s.title, "place": s.place, "waits_for_you": s.waits_for_you}
                for s in STEPS
            ],
            "projects": [
                {
                    "id": p.id,
                    "name": p.name,
                    "goal": p.goal,
                    "own": paths.holding(p.id) == paths.own_projects,
                    "tests": [
                        {
                            "id": t.id,
                            "name": t.name,
                            "note": t.note,
                            "caution": t.caution,
                            "questions": len(t.rows),
                        }
                        for t in p.tests
                    ],
                    "main_test": p.main_test,
                    "judge": measure.reader_name(p),
                    "form": p.form.name,
                    "judged": p.judged,
                    "ruled": p.ruled,
                    "judge_check": p.check,
                    "judge_refusal": p.judge_refusal,
                    "stays_here": p.stays_here,
                    "writable": p.writable,
                    "source": p.source,
                    "variants": p.labels | {measure.TRAINED: measure.TRAINED_LABEL},
                    "default_examples": p.default_examples,
                    "metrics": p.metric_labels,
                    "main_metric": p.main_metric,
                    "starters": len(p.starters),
                    "waiting": {
                        writer: examples.count(connection, p.id, writer=writer, status="pending")
                        for writer in WRITERS
                    },
                    "languages": p.languages,
                    "topics": p.topic_labels,
                    "approved": {
                        writer: examples.count(connection, p.id, writer=writer, status="approved")
                        for writer in WRITERS
                    },
                }
                for p in projects
            ],
            "games": games.listed(paths.projects),
            "models": [
                {
                    **entry,
                    "estimates": estimate.typical(
                        earlier,
                        model=entry["id"],
                        examples=projects[0].default_examples,
                        settings=STARTING_SETTINGS,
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
                "closed": PREVIEW_OFF if previewing() else "",
                "limit_usd": bounds.CLAUDE_LIMIT_USD,
                "spent_usd": claude_spent,
                "left_usd": ledger.claude_left(connection, account),
                "ask_usd": saphira.ceilings(writer),
                "question_chars": bounds.MAX_QUESTION_CHARS,
                "looks": bounds.SAPHIRA_LOOKS,
                "calls": bounds.SAPHIRA_CALLS,
            },
            "trouble": health.trouble,
            "budget": {
                "limit_usd": bounds.gpu_budget_usd(),
                "spent_usd": spent,
                "held_usd": held,
                "estimated_usd": ledger.estimated(connection, gpu_account),
            },
            "benchmark_names": {benchmark.id: benchmark.name for benchmark in offered.BENCHMARKS},
            "limits": {
                "max_loops": bounds.MAX_LOOPS,
                "side_by_side": bounds.MAX_SIDE_BY_SIDE,
                "card_minutes": bounds.STARTUP_MAX_SECONDS // 60,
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
                    "score": None if row["id"] in hidden else engine.best_score(connection, row["id"]),
                    "at": engine.at_step(connection, row["id"]),
                    "group": together.group_of(connection, row["id"]),
                    "version": library.version_of(connection, row["id"], row["loop"]),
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
        settings: AskedSettings,
    ) -> dict:
        held = examples.to_learn(connection, project, writer=writer)
        chosen = load_project(paths.holding(project), project)
        earlier = estimate.past(connection)
        learned = len(held) + round(new_examples * (1 - 1 / bounds.VALIDATION_ONE_IN))
        uses = claude_uses(
            new_examples=new_examples,
            max_loops=max_loops,
            writer=writer,
            writer_model=writer_model,
            pilot_model=pilot_model,
            waiting=examples.unchecked(connection, project, writer=writer),
        )
        most = round(sum(uses.values()), 2)
        return {
            "estimates": {
                entry.id: estimate.typical(
                    earlier,
                    model=entry.id,
                    examples=learned,
                    settings=settings,
                    like=held,
                )
                for entry in catalogue.MODELS
            },
            "checks": {
                "always": benchmark_results.always(paths.projects, chosen),
                "instead": benchmark_desk.answers_instead(chosen),
                "offered": {
                    entry.id: benchmark_desk.offers(connection, paths, entry.id) for entry in catalogue.MODELS
                },
            },
            "stopping": patience.replay(connection),
            "claude_ceiling_usd": most,
            "claude_uses": {name: round(usd, 2) for name, usd in uses.items()},
            "refusal": training_off(trainer.name)
            or ledger.claude_refusal(
                connection, account="claude" if writer == "claude" else "stand-in", worst_usd=most
            ),
        }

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

    @app.get("/api/games/{game_id}")
    def game(game_id: str) -> dict:
        return games.result(paths, game_id)

    @app.get("/api/games/{game_id}/tests/{task_id}")
    def one_game(game_id: str, task_id: str) -> dict:
        return games.one_game(paths, game_id, task_id)

    @app.get("/api/games/{game_id}/training")
    def training_games(game_id: str, page: int = 0, depth: int | None = None) -> dict:
        return games.training_games(paths, game_id, page=page, depth=depth)

    @app.get("/api/games/{game_id}/training/{number}")
    def training_game(game_id: str, number: int) -> dict:
        return games.training_game(paths, game_id, number)

    @app.post("/api/games/{game_id}/version")
    def add_version(game_id: str, _: Body) -> dict:
        return games.add_version(paths, game_id)

    @app.delete("/api/games/{game_id}/version")
    def remove_version(game_id: str) -> dict:
        return games.remove_version(paths, game_id)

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
        chosen = {"subject": body.subject, "agents": body.agents}
        return {"id": swarm_desk.ask(connection, paths, trainer, **chosen)}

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

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/checks")
    def read_checks(pipeline_id: str, loop: int, connection: Database) -> dict:
        return benchmark_desk.table(
            connection, paths, trainer, owner(connection, pipeline_id), pipeline_id, loop
        )

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/checks")
    def add_checks(pipeline_id: str, loop: int, body: MoreChecks, connection: Database) -> dict:
        project = owner(connection, pipeline_id)
        benchmark_desk.ask(connection, paths, trainer, project, pipeline_id, loop, body.wanted)
        return benchmark_desk.table(connection, paths, trainer, project, pipeline_id, loop)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/checks/stop")
    def stop_checks(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        benchmark_desk.stop(connection, pipeline_id, loop)
        project = owner(connection, pipeline_id)
        return benchmark_desk.table(connection, paths, trainer, project, pipeline_id, loop)

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/checks/{name}")
    def answers_of_a_check(pipeline_id: str, loop: int, name: str, connection: Database) -> dict:
        project = owner(connection, pipeline_id)
        return benchmark_desk.answers(connection, paths, project, pipeline_id, loop, name)

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/activations")
    def read_activations(pipeline_id: str, loop: int, connection: Database) -> dict:
        return activations.read(connection, paths, owner(connection, pipeline_id), pipeline_id, loop)

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/activations/{one}")
    def read_message(pipeline_id: str, loop: int, one: str, connection: Database) -> dict:
        return activations.message(connection, paths, owner(connection, pipeline_id), pipeline_id, loop, one)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/activations")
    def measure_activations(pipeline_id: str, loop: int, body: Reading, connection: Database) -> dict:
        project = owner(connection, pipeline_id)
        activations.ask(connection, paths, trainer, project, pipeline_id, loop, body.message)
        return activations.read(connection, paths, project, pipeline_id, loop)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/activations/stop")
    def stop_activations(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        project = owner(connection, pipeline_id)
        activations.stop(connection, pipeline_id, loop)
        return activations.read(connection, paths, project, pipeline_id, loop)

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

    def ruled(project_id: str) -> Project:
        project = load_project(paths.holding(project_id), project_id)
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

    @app.get("/api/projects/{project_id}/prompts")
    def read_prompts(project_id: str, model: str, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return prompt_check.view(connection, paths, trainer, project, model)

    @app.post("/api/projects/{project_id}/prompts")
    def measure_prompts(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        prompt_check.ask(connection, paths, trainer, project, body.model)
        return prompt_check.view(connection, paths, trainer, project, body.model)

    @app.post("/api/projects/{project_id}/prompts/stop")
    def stop_prompts(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        prompt_check.stop(connection, project, body.model)
        return prompt_check.view(connection, paths, trainer, project, body.model)

    @app.get("/api/projects/{project_id}/next-set")
    def next_set(project_id: str, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return change_desk.next_set(connection, project, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes")
    def ask_for_change(project_id: str, body: ChangeAsked, connection: Database) -> dict:
        project, writer = load_project(paths.holding(project_id), project_id), writer_of(trainer.name)
        work = change_desk.ask(connection, project, **body.model_dump(), writer=writer, trainer=trainer.name)
        start_drafting(work)
        return change_desk.view(connection, project, work.change, writer=writer)

    @app.get("/api/projects/{project_id}/changes/{change_id}")
    def one_change(project_id: str, change_id: str, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return change_desk.view(connection, project, change_id, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes/by-hand")
    def change_by_hand(project_id: str, body: ChangeByHand, connection: Database) -> dict:
        project, writer = load_project(paths.holding(project_id), project_id), writer_of(trainer.name)
        made = change_desk.by_hand(connection, project, steps=body.steps, writer=writer)
        return change_desk.view(connection, project, made, writer=writer)

    @app.post("/api/projects/{project_id}/changes/{change_id}/apply")
    def apply_change(project_id: str, change_id: str, body: ChangeAgreed, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return change_desk.apply(connection, project, change_id, sha=body.sha, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes/{change_id}/undo")
    def undo_change(project_id: str, change_id: str, _: Body, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return change_desk.undo(connection, project, change_id, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes/{change_id}/stop")
    def stop_change(project_id: str, change_id: str, _: Body, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return change_desk.stop(connection, project, change_id, writer=writer_of(trainer.name))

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

    @app.get("/api/projects/{project_id}/advice/{turn_id}")
    def read_advice(project_id: str, turn_id: str, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return advice.read(connection, project, turn_id, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/talk/files")
    def give_files(project_id: str, body: FilesForSaphira, connection: Database) -> dict:
        project = load_project(paths.holding(project_id), project_id)
        return saphira.add_files(connection, paths, project, talk_id=body.talk, drop_id=body.drop)

    @app.post("/api/projects/{project_id}/talk/stop")
    def stop_saphira(project_id: str, _: Body, connection: Database) -> dict:
        saphira.stop(connection, load_project(paths.holding(project_id), project_id).id)
        return {"ok": True}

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

    @app.get("/api/datasets/about")
    def about_dataset(dataset: Annotated[str, Query(max_length=300)]) -> dict:
        return {**hub.about(dataset), "most_rows": bounds.HUB_ROWS}

    @app.get("/api/datasets/chosen")
    def chosen_datasets() -> dict:
        return shelf.listed()

    @app.post("/api/datasets/summary")
    def dataset_summary(body: DatasetSummary) -> dict:
        return bringing.of(paths, **body.model_dump())

    @app.post("/api/datasets/look")
    def look_at_dataset(body: DatasetLook) -> dict:
        return dataset.look(**body.model_dump())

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

    if web is not None:
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
