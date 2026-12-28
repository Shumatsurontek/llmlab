"""What the page may send, with its limits, and what several groups of addresses share."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from typing import Annotated, Literal

from fastapi import Depends, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from studio import catalogue, saphira
from studio import limits as bounds
from studio.benchmarks import offered
from studio.db import session
from studio.drafts import idea
from studio.games import teach
from studio.settings import BEFORE_THE_AUTOMATIC_CARD, SentSettings, TrainSettings, Version
from studio.swarms.limits import TALK_AGENTS
from studio.traces import share, usecase

TRACE_FILES, FILE_COLUMNS = "/api/traces/files", "/api/traces/files/columns"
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
Versions = Annotated[list[Version], Field(max_length=len(catalogue.METHODS))]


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
    wanted: Annotated[
        list[Literal[*offered.MEASURED_AGAIN]],
        Field(min_length=1, max_length=len(offered.MEASURED_AGAIN)),
    ]


MeadowPlace = Annotated[int, Field(ge=0, lt=TALK_AGENTS)]


class Seat(Body):
    agent: Annotated[str, Field(max_length=100)]
    place: MeadowPlace
    color: Annotated[str, Field(max_length=20)]


class GamesToLearn(Body):
    games: Literal[*teach.AMOUNTS]


class NewConversation(Body):
    subject: Annotated[str, Field(max_length=bounds.MAX_CHAT_CHARS)]
    seats: Annotated[list[Seat], Field(max_length=TALK_AGENTS)]


class GroupChange(Body):
    """Who joins, who leaves, or both at once: then the newcomer takes the other's place."""

    joins: Annotated[str, Field(max_length=100)] | None
    leaves: Annotated[str, Field(max_length=100)] | None
    place: MeadowPlace | None


class ChangeNumber(Body):
    number: Annotated[int, Field(ge=0)]


class Move(Body):
    agent: Annotated[str, Field(max_length=100)]
    place: MeadowPlace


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


class DatasetPart(Body):
    dataset: Annotated[str, Field(max_length=300)]
    config: Annotated[str, Field(max_length=200)]
    split: Annotated[str, Field(max_length=200)]


class DatasetSelection(Body):
    """Which rows are kept: the values of some columns, the longest example (0 for the studio's own limit),
    and whether the reasoning written before an answer is learned too."""

    keep: Annotated[dict[ColumnName, Annotated[list[ColumnName], Field(max_length=40)]], Field(max_length=8)]
    tokens: Literal[0, 1024, 2048, 4096]
    thoughts: bool


class DatasetSummary(DatasetPart):
    """An empty part means the first one. `chosen` names the columns when the person picked them, and `take`
    is how many rows they would take, 0 for as many as the studio can."""

    chosen: ColumnsChosen | None
    selection: DatasetSelection | None = None
    take: Annotated[int, Field(ge=0, le=bounds.HUB_ROWS)] = 0


class DatasetImport(DatasetPart):
    """`labels` are those to keep when there are too many, and `ticket` the name to follow the reading by."""

    chosen: ColumnsChosen
    rows: DatasetRows
    labels: Annotated[list[str], Field(min_length=2, max_length=usecase.MOST_LABELS)] | None = None
    chosen_rows: DatasetSelection | None = None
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


def database(request: Request) -> Iterator[sqlite3.Connection]:
    with session(request.app.state.paths.database) as connection:
        yield connection


Database = Annotated[sqlite3.Connection, Depends(database)]
