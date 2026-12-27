"""Reads the files that hold conversations. Each source has one known shape, and anything else is refused.

Checked on 26 December 2026. Chat files: the guides of OpenAI and Anthropic. LangSmith: its page "Run (span)
data format" and the runs that langchain-core 1.9.6 sends. Claude Code 2.1.356 and Codex 0.166.0: session
files that these programs wrote for made-up conversations. Both say their format can change, so a kind of line
that isn't in the lists below is counted and shown.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from studio.errors import Refused, StudioError
from studio.limits import MAX_CONVERSATIONS, MAX_MESSAGES_PER_CONVERSATION, MAX_TRACE_FILE_BYTES
from studio.traces import columns
from studio.traces.conversation import Conversation, Message, call_text
from studio.traces.messages import Unreadable, joined, read_message, read_messages

CAN_READ = (
    "chat messages in JSONL, as OpenAI or Anthropic write them, runs exported from LangSmith, "
    "session files of Claude Code or Codex, and CSV tables with a message and an answer column"
)
CSV = ".csv"
SEPARATORS = (",", ";", "\t")
SUFFIXES = (".jsonl", ".json", ".ndjson", ".parquet", CSV)
THREAD_NAMES = ("conversation_id", "thread_id", "session_id")
FIELDS_SHOWN = 6
LANGSMITH_FIELDS = {"run_type", "inputs", "outputs"}
THREAD_KEYS = ("thread_id", "session_id", "conversation_id")
CONVERSATION_KEYS = ("conversation_id", "thread_id", "session_id", "id")
PERSON_KEYS = ("user_id", "customer_id", "user")
DATE_KEYS = ("created_at", "timestamp", "date")
CLAUDE_CODE_OTHERS = {
    "api-request",
    "api-request-blob",
    "api-request-route",
    "api-request-shape",
    "atis-latch",
    "attachment",
    "cost-state",
    "file-history-snapshot",
    "last-prompt",
    "mode",
    "permission-mode",
    "progress",
    "queue-operation",
    "summary",
    "system",
    "tools-used",
}
ADDED_TEXT = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
OWN_COMMANDS = ("<command-name>", "<command-message>", "<local-command-")
SAID = ("user", "assistant")
CODEX_OTHERS = {"event_msg", "session_meta", "token_usage_record", "turn_context", "world_state"}
CODEX_CALLS = {"function_call": "arguments", "custom_tool_call": "input"}
CODEX_RESULTS = {"function_call_output", "custom_tool_call_output"}
CODEX_CONTEXT = ("# AGENTS.md instructions", "<environment_context>", "<user_instructions>")


class NotWhole(StudioError):
    """A file that stops in the middle. What comes before can be used, when the person says so."""

    def __init__(self, message: str, *, whole: int) -> None:
        super().__init__(message)
        self.whole = whole


class ColumnsUnsure(StudioError):
    """A table whose names don't say which column is the message or the answer. The person can."""


@dataclass(frozen=True, kw_only=True)
class Reading:
    """`fields` says where each thing was found, and `not_used` counts what was seen and left out."""

    format: str
    conversations: tuple[Conversation, ...]
    fields: dict[str, str]
    not_used: dict[str, int] = field(default_factory=dict)


def _of_value(row: dict, keys: tuple[str, ...]) -> str:
    return next((str(row[key]) for key in keys if row.get(key) not in (None, "")), "")


def _rows(path: Path, name: str, *, only_whole: bool) -> list[dict]:
    if path.suffix == ".parquet":
        return _parquet(path, name)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        if path.suffix == CSV:
            raise StudioError(f"{name} isn't in UTF-8. Save it again as CSV UTF-8.") from error
        raise StudioError(f"{name} isn't a text file. I can read {CAN_READ}.") from error
    if not text.strip():
        raise StudioError(f"{name} is empty")
    if path.suffix == CSV:
        return _csv(text, name)
    if text.lstrip().startswith("["):
        try:
            found = json.loads(text)
        except json.JSONDecodeError as error:
            raise StudioError(f"{name} isn't valid JSON, at line {error.lineno}. Export it again.") from error
        return _objects(found, name)
    rows: list = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            if number == 1:
                raise StudioError(f"{name} isn't JSON. I can read {CAN_READ}.") from error
            if only_whole:
                break
            raise NotWhole(
                f"{name} is broken at line {number:,}. The export was probably cut. "
                f"The {len(rows):,} lines before it are whole.",
                whole=len(rows),
            ) from error
    return _objects(rows, name)


def _csv(text: str, name: str) -> list[dict]:
    """A row with more cells than the header means a broken quote: the file is refused rather than guessed."""
    header = text.lstrip().split("\n", 1)[0]
    read = csv.DictReader(
        io.StringIO(text, newline=""), delimiter=max(SEPARATORS, key=header.count), strict=True
    )
    try:
        named = [column.strip() for column in read.fieldnames or ()]
        twice = next((column for column in named if named.count(column) > 1), None)
        if twice is not None:
            raise StudioError(f"{name} has two columns named {twice!r}. Rename one, then drop it again.")
        read.fieldnames = named
        rows = []
        for row in read:
            if None in row:
                raise StudioError(f"{name}: line {read.line_num:,} has more cells than there are columns.")
            rows.append(row)
    except csv.Error as error:
        raise StudioError(f"{name} is broken at line {read.line_num:,}. Export it again.") from error
    return _objects(rows, name)


def _objects(rows: list, name: str) -> list[dict]:
    if not rows:
        raise StudioError(f"{name} is empty")
    wrong = next((number for number, row in enumerate(rows, 1) if not isinstance(row, dict)), None)
    if wrong is not None:
        raise StudioError(f"{name}: entry {wrong:,} isn't an object. I can read {CAN_READ}.")
    return rows


def _parquet(path: Path, name: str) -> list[dict]:
    import pyarrow
    import pyarrow.parquet

    try:
        table = pyarrow.parquet.read_table(path)
    except pyarrow.ArrowException as error:
        raise StudioError(f"{name} isn't a valid Parquet file. Export it again.") from error
    return _objects(table.to_pylist(), name)


def _too_many(count: int, name: str) -> Refused:
    return Refused(
        f"{name} holds {count:,} conversations. The studio reads {MAX_CONVERSATIONS:,} at a time. "
        "Export fewer days, or keep fewer rows."
    )


def _unsure(rows: list[dict], held: list[columns.Column], name: str) -> StudioError:
    """Why this table can't be read by itself, and whether the person can say what its columns are."""
    alike = name.casefold().endswith(CSV) or all(row.keys() == rows[0].keys() for row in rows)
    texts = [column for column in held if column.kind == columns.TEXT]
    if alike and texts and sum(column.kind in columns.READABLE for column in held) > 1:
        if len(rows) > MAX_CONVERSATIONS and not {column.name for column in held} & set(THREAD_NAMES):
            return _too_many(len(rows), name)
        return ColumnsUnsure(
            f"Choose which columns of {name} the model reads, and which one it answers with."
        )
    if alike and len(held) == len(texts) == 1:
        blank = [column for column in rows[0] if column != held[0].name]
        named = ", ".join(f'"{column}"' for column in blank[:FIELDS_SHOWN])
        said = f"{named} {'is' if len(blank) == 1 else 'are'} empty in every row. " if blank else ""
        return StudioError(
            f'Only the column "{held[0].name}" of {name} holds something. {said}'
            "A model learns from messages with their answers."
        )
    seen = ", ".join(list(rows[0])[:FIELDS_SHOWN]) or "no field"
    return StudioError(
        f"I don't know the format of {name}. Its first line has: {seen}. I can read {CAN_READ}."
    )


def _kind(rows: list[dict], name: str) -> str:
    """The one source whose marks are on every line that should have them."""
    first = rows[0]
    if all(isinstance(row.get("messages"), list) for row in rows):
        return "chat"
    if all(set(row) >= LANGSMITH_FIELDS for row in rows):
        return "langsmith"
    if first.get("type") == "session_meta" and all("payload" in row and "type" in row for row in rows):
        return "codex"
    if any("sessionId" in row and "uuid" in row and "message" in row for row in rows):
        return "claude-code"
    odd = next((n for n, row in enumerate(rows, 1) if not isinstance(row.get("messages"), list)), 1)
    if isinstance(first.get("messages"), list):
        raise StudioError(f"{name}: line {odd:,} has no `messages`, unlike the first one. Nothing was read.")
    held = columns.seen_in(rows)
    if not columns.refusal(held, columns.guess(held)):
        return "table"
    raise _unsure(rows, held, name)


def _made(messages: Callable[[], tuple[Message, ...]], **about: str) -> Conversation:
    try:
        found, problem = messages(), ""
        if len(found) > MAX_MESSAGES_PER_CONVERSATION:
            found, problem = (), f"More than {MAX_MESSAGES_PER_CONVERSATION} messages"
    except Unreadable as error:
        found, problem = (), str(error)
    return Conversation(messages=found, problem=problem, **about)


def _chat(rows: list[dict], name: str) -> Reading:
    found, extra = [], Counter()
    used = {"messages", "system", "metadata", "model", "tools", "rating"}
    used |= {*CONVERSATION_KEYS, *PERSON_KEYS, *DATE_KEYS}
    for number, row in enumerate(rows, 1):
        about = {**(row.get("metadata") if isinstance(row.get("metadata"), dict) else {}), **row}
        extra.update(f"field {key}" for key in row if key not in used)
        found.append(
            _made(
                lambda row=row: read_messages(row["messages"], system=row.get("system")),
                id=_of_value(about, CONVERSATION_KEYS) or f"{name}:{number}",
                at=_of_value(about, DATE_KEYS),
                rated=_rating(row.get("rating")),
                written_by=str(row.get("model") or ""),
                person=_of_value(about, PERSON_KEYS),
                source=f"{name}, line {number}",
            )
        )
    fields = {"Messages": "messages", "Conversation": "one per line", "Written by": "model"}
    return Reading(format="Chat messages", conversations=tuple(found), fields=fields, not_used=dict(extra))


def _table(rows: list[dict], name: str, chosen: dict | None = None) -> Reading:
    """One question and its answer per row. Rows of the same conversation are put back together, in order, so
    that it can't be on both sides of the test."""
    held = columns.seen_in(rows)
    chosen = chosen or columns.guess(held)
    known, taken = columns.checked(held, chosen), set(columns.used(chosen))
    thread = next((key for key in THREAD_NAMES if key in known and key not in taken), "")
    together: dict[str, list[tuple[int, dict]]] = {}
    for number, row in enumerate(rows, 1):
        together.setdefault(str(row.get(thread) or "") or f"{name}:{number}", []).append((number, row))

    def said(own: list[tuple[int, dict]]) -> tuple[Message, ...]:
        each = [columns.messages(row, known, chosen) for _, row in own]
        return (*each[0], *(message for more in each[1:] for message in more if message.role != "system"))

    found = [
        _made(
            lambda own=own: said(own),
            id=place,
            at=_of_value(own[0][1], DATE_KEYS),
            person=_of_value(own[0][1], PERSON_KEYS),
            source=f"{name}, row {own[0][0]}",
        )
        for place, own in together.items()
    ]
    about = {*taken, thread, *PERSON_KEYS, *DATE_KEYS}
    fields = {
        "Messages": chosen[columns.MESSAGES],
        "Message": chosen[columns.QUESTION],
        "Added to the message": ", ".join(chosen[columns.MORE]),
        "Answer": chosen[columns.ANSWER],
        "Conversation": thread or "one per row",
    }
    return Reading(
        format="Table",
        conversations=tuple(found),
        fields={label: column for label, column in fields.items() if column},
        not_used={f"column {name}": len(rows) for name in known if name not in about},
    )


def _rating(value: object) -> str:
    if isinstance(value, bool) or value in (0, 1, -1):
        return "good" if value in (True, 1) else "bad"
    known = {"good": "good", "up": "good", "bad": "bad", "down": "bad"}
    return known.get(str(value).casefold(), "")


def _json(value: object) -> dict:
    """The bulk export writes nested values as JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _batch(messages: object) -> object:
    """LangChain sends a list of conversations, of one item for a chat."""
    if isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], list):
        return messages[0]
    return messages


def _langsmith_answer(outputs: dict) -> list:
    if isinstance(outputs.get("generations"), list):
        first = outputs["generations"][0] if outputs["generations"] else []
        first = first[0] if isinstance(first, list) and first else first
        return [first["message"]] if isinstance(first, dict) and "message" in first else []
    if isinstance(outputs.get("choices"), list) and outputs["choices"]:
        return [outputs["choices"][0].get("message")]
    if isinstance(outputs.get("messages"), list):
        return _batch(outputs["messages"])
    if isinstance(outputs.get("message"), dict):
        return [outputs["message"]]
    return [outputs] if outputs.get("role") else []


def _langsmith_rating(row: dict) -> str:
    """The mean of the first score between 0 and 1. A mixed or missing one gives no rating."""
    for stats in _json(row.get("feedback_stats")).values():
        average = stats.get("avg") if isinstance(stats, dict) else None
        if average in (0, 1):
            return "good" if average else "bad"
    return ""


def _whole(one: Conversation, two: Conversation) -> Conversation:
    """The call that holds the most messages, unless the last one can't be read: then nothing is whole."""
    first, last = sorted((one, two), key=lambda call: call.at)
    if last.problem:
        return last
    chosen, other = (last, first) if len(last.messages) >= len(first.messages) else (first, last)
    return replace(chosen, rated=chosen.rated or other.rated)


def _langsmith(rows: list[dict], name: str) -> Reading:
    """One conversation per thread. Its longest model call holds every message before the answer."""
    skipped, threads = Counter(), {}
    for number, row in enumerate(rows, 1):
        if row["run_type"] != "llm":
            skipped[f"runs of type {str(row['run_type'])[:20]}"] += 1
            continue
        if row.get("error"):
            skipped["model calls that failed"] += 1
            continue
        metadata = _json(_json(row.get("extra")).get("metadata"))
        thread = _of_value(metadata, THREAD_KEYS) or str(row.get("trace_id") or row.get("id") or number)
        inputs, outputs = _json(row["inputs"]), _json(row["outputs"])
        asked, answer = _batch(inputs.get("messages")), _langsmith_answer(outputs)

        def messages(asked=asked, answer=answer, inputs=inputs) -> tuple[Message, ...]:
            if not isinstance(asked, list):
                raise Unreadable("Its inputs hold no chat messages")
            if not answer:
                raise Unreadable("Its outputs hold no answer that the studio knows")
            return read_messages([*asked, *answer], system=inputs.get("system"))

        made = _made(
            messages,
            id=thread,
            at=str(row.get("start_time") or ""),
            rated=_langsmith_rating(row),
            written_by=str(metadata.get("ls_model_name") or ""),
            person=_of_value(metadata, PERSON_KEYS),
            source=f"{name}, line {number}",
        )
        kept = threads.get(thread)
        if kept is None:
            threads[thread] = made
            continue
        skipped["earlier calls of the same conversation"] += 1
        threads[thread] = _whole(kept, made)
    if not threads:
        raise StudioError(
            f"{name} holds runs from LangSmith, but no model call. Export the runs of type llm."
        )
    fields = {
        "Message": "inputs.messages",
        "Answer": "outputs",
        "Conversation": "extra.metadata.thread_id or session_id, else trace_id",
        "Date": "start_time",
        "Rating": "feedback_stats, when its mean is 0 or 1",
        "Written by": "extra.metadata.ls_model_name",
    }
    return Reading(
        format="LangSmith", conversations=tuple(threads.values()), fields=fields, not_used=dict(skipped)
    )


def _followed(rows: list[dict]) -> list[dict]:
    """The lines of the conversation as it ended. Going back in a session leaves the old branch in the file.

    Calls made together, and their results, hang from different lines but belong to the same turn.
    """
    by_id = {row["uuid"]: row for row in rows if isinstance(row.get("uuid"), str)}
    said = [row for row in by_id.values() if row.get("type") in SAID and not row.get("isSidechain")]
    at, kept = said[-1]["uuid"] if said else None, set()
    while at in by_id and at not in kept:
        kept.add(at)
        at = by_id[at].get("parentUuid") or by_id[at].get("logicalParentUuid")
    turns = {by_id[line]["message"].get("id") for line in kept if by_id[line].get("type") == "assistant"}
    kept |= {row["uuid"] for row in said if row["type"] == "assistant" and row["message"].get("id") in turns}
    return [row for row in said if row["uuid"] in kept or row.get("sourceToolAssistantUUID") in kept]


def _written(message: Message) -> Message:
    """What the program added to the words of a person: reminders, and the traces of its own commands."""
    if message.role != "user":
        return message
    text = ADDED_TEXT.sub("", message.text).strip()
    return Message(role="user", text="" if text.startswith(OWN_COMMANDS) else text)


def _claude_code(rows: list[dict], name: str) -> Reading:
    sessions: dict[str, list[dict]] = {}
    skipped = Counter()
    for row in rows:
        kind = row.get("type")
        if kind not in SAID and kind not in CLAUDE_CODE_OTHERS:
            skipped[f"lines of type {str(kind)[:30]}"] += 1
        skipped["messages of a subagent"] += kind in SAID and bool(row.get("isSidechain"))
        sessions.setdefault(str(row.get("sessionId")), []).append(row)
    for session, lines in list(sessions.items()):
        followed = _followed(lines)
        own = sum(line.get("type") in SAID and not line.get("isSidechain") for line in lines)
        skipped["messages of a branch that was left"] += own - len(followed)
        sessions[session] = [
            line
            for line in followed
            if not line.get("isMeta")
            and not line.get("isCompactSummary")
            and line["message"].get("model") != "<synthetic>"
        ]
    sessions = {session: lines for session, lines in sessions.items() if lines}
    if not sessions:
        raise StudioError(f"{name} is a session of Claude Code without any message")
    found = []
    for session, lines in sessions.items():
        models = [line["message"].get("model") for line in lines if line["type"] == "assistant"]
        found.append(
            _made(
                lambda lines=lines: joined(
                    [_written(m) for line in lines for m in read_message(line["message"])]
                ),
                id=session,
                at=str(lines[-1].get("timestamp") or ""),
                written_by=str(next(filter(None, reversed(models)), "")),
                source=name,
            )
        )
    fields = {
        "Message": "message, in lines of type user",
        "Answer": "message, in lines of type assistant",
        "Conversation": "sessionId",
        "Date": "timestamp",
        "Written by": "message.model",
    }
    not_used = {why: count for why, count in skipped.items() if count}
    return Reading(format="Claude Code", conversations=tuple(found), fields=fields, not_used=not_used)


def _is_context(payload: dict) -> bool:
    """What Codex adds by itself is sent as if the person had written it."""
    about = payload.get("internal_chat_message_metadata_passthrough") or {}
    kinds = about.get("content_item_kinds")
    if payload["role"] == "user" and kinds:
        return not any(str(kind).startswith("user.") for kind in kinds)
    first = next((str(part.get("text") or "") for part in payload.get("content") or []), "")
    return payload["role"] == "developer" or (
        payload["role"] == "user" and first.lstrip().startswith(CODEX_CONTEXT)
    )


def _codex_message(payload: dict) -> list[Message]:
    kind = payload.get("type")
    if kind == "message":
        return [] if _is_context(payload) else read_message(payload)
    if kind in CODEX_CALLS:
        given = payload.get(CODEX_CALLS[kind])
        if kind == "function_call":
            return read_message({"role": "assistant", "content": None, "tool_calls": [payload]})
        return [Message(role="assistant", text=call_text(str(payload.get("name")), {"input": given}))]
    if kind in CODEX_RESULTS:
        output = payload.get("output")
        return [Message(role="tool", text=output if isinstance(output, str) else json.dumps(output))]
    if kind == "reasoning":
        return []
    raise Unreadable(f"It holds a step that the studio doesn't know: {str(kind)[:40]}")


def _codex(rows: list[dict], name: str) -> Reading:
    about, model, items, skipped = rows[0]["payload"], "", [], Counter()
    for row in rows:
        if row["type"] == "response_item":
            items.append(row["payload"])
        elif row["type"] == "turn_context":
            model = str(row["payload"].get("model") or model)
        else:
            skipped[f"lines of type {str(row['type'])[:30]}"] += row["type"] not in CODEX_OTHERS
    made = _made(
        lambda: joined([message for item in items for message in _codex_message(item)]),
        id=str(about.get("id") or name),
        at=str(rows[-1].get("timestamp") or ""),
        written_by=model,
        source=name,
    )
    fields = {
        "Message": "payload, in lines of type response_item",
        "Conversation": "one per file",
        "Date": "timestamp",
        "Written by": "model, in turn_context",
    }
    not_used = {why: count for why, count in skipped.items() if count}
    return Reading(format="Codex", conversations=(made,), fields=fields, not_used=not_used)


READERS: dict[str, Callable[[list[dict], str], Reading]] = {
    "chat": _chat,
    "langsmith": _langsmith,
    "claude-code": _claude_code,
    "codex": _codex,
    "table": _table,
}


def _numbered(conversations: Iterator[Conversation]) -> tuple[Conversation, ...]:
    """Two files can hold the same identifier for different conversations."""
    seen, found = Counter(), []
    for conversation in conversations:
        seen[conversation.id] += 1
        again = seen[conversation.id]
        found.append(conversation if again == 1 else replace(conversation, id=f"{conversation.id}#{again}"))
    return tuple(found)


def rows_of(path: Path, name: str, *, only_whole: bool = False) -> list[dict]:
    if path.suffix not in SUFFIXES:
        raise StudioError(f"I can't learn from {name}. I can read {CAN_READ}.")
    if path.stat().st_size > MAX_TRACE_FILE_BYTES:
        raise Refused(f"{name} is over {MAX_TRACE_FILE_BYTES // 1_000_000} MB. Export fewer days at a time.")
    return _rows(path, name, only_whole=only_whole)


def read_file(path: Path, name: str, *, only_whole: bool = False, chosen: dict | None = None) -> Reading:
    """`chosen` says what each column is for, when the person had to say it."""
    rows = rows_of(path, name, only_whole=only_whole)
    reading = _table(rows, name, chosen) if chosen else READERS[_kind(rows, name)](rows, name)
    if len(reading.conversations) > MAX_CONVERSATIONS:
        raise _too_many(len(reading.conversations), name)
    return replace(reading, conversations=_numbered(iter(reading.conversations)))
