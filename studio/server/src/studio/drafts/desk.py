"""The drafts on the desk: each one goes from a sentence to a proposal, to written rows, to a use case.

Claude works only after a click that showed its highest price. Every call that ends is saved at once, so a
stop or a failure keeps what was paid for.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from pydantic import ValidationError

from studio import claude_cli, engine, ledger
from studio.checks import grams, nearly_the_same, normalise
from studio.config import Paths
from studio.db import dumps, get_setting, now, session, transaction
from studio.drafts import idea as ideas
from studio.drafts.idea import Idea
from studio.errors import Refused, Stopped, StudioError
from studio.examples import STAND_IN
from studio.limits import (
    CLAUDE_ASK_USD,
    CLAUDE_EXAMPLES_PER_CALL,
    CLAUDE_WRITE_USD,
    MAX_DRAFT_EXAMPLES,
    MAX_DRAFT_TEST,
    MAX_DRAFTS,
    MAX_QUESTION_CHARS,
)
from studio.pipeline.context import CONFIG_DIR_SETTING
from studio.pipeline.jobs import no_room
from studio.settings import STARTING_SETTINGS
from studio.traces.usecase import kind_of_answer
from studio.writer import WRITERS, calls_needed

IDEA, EXAMPLES, TEST = "idea", "examples", "test"
MOST = {EXAMPLES: MAX_DRAFT_EXAMPLES, TEST: MAX_DRAFT_TEST}
CENT = 0.01
TOOL_ANSWER_CHARS = 300
CLOSE_TO_TEST, CLOSE_TO_ANOTHER = "too close to a test message", "too close to another message"
NOT_AN_ANSWER, REPEATED = "an answer that is not allowed", "written twice"
CLAUDE, PERSON = "Claude", "you"
LOST = "The studio stopped while Claude was working"


@dataclass(frozen=True, kw_only=True)
class Sheet:
    """What Claude receives to write rows: everything the person agreed on, and never a test message."""

    id: str
    instructions: str
    topics: tuple[tuple[str, int], ...]
    themes: tuple[str, ...]
    languages: tuple[str, ...]
    question_chars: int
    answer_chars: int
    baseline_examples: tuple[tuple[str, str], ...]
    starters: tuple[dict, ...] = ()
    judged: bool = False


@dataclass(frozen=True, kw_only=True)
class Work:
    """One job that was accepted, with the money set aside for it."""

    draft: str
    part: str
    entry: str
    writer: str
    model: str
    worst_usd: float
    count: int = 0


@dataclass
class Bill:
    """A call whose cost is unknown counts as the most it could cost."""

    spent: float = 0.0
    note: str = "use case"


@dataclass
class Seen:
    """Messages already kept, to find one that says almost the same."""

    exact: set[str] = field(default_factory=set)
    held: list[frozenset[str]] = field(default_factory=list)

    @classmethod
    def of(cls, messages: Iterable[str]) -> Seen:
        found = cls()
        for message in messages:
            found.add(message)
        return found

    def add(self, message: str) -> None:
        text = normalise(message)
        self.exact.add(text)
        self.held.append(grams(text))

    def close(self, message: str) -> bool:
        text = normalise(message)
        own = grams(text)
        return text in self.exact or any(nearly_the_same(own, other) for other in self.held)


def _known(connection: sqlite3.Connection, draft_id: str) -> dict:
    row = connection.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
    if row is None:
        raise StudioError("There is no such draft")
    parts = ("idea", "rules", "examples", "test", "left_out")
    return {**dict(row), **{name: json.loads(row[name]) for name in parts}}


def _save(connection: sqlite3.Connection, draft_id: str, **changes: object) -> None:
    written = {n: v if isinstance(v, str | int | float) else dumps(v) for n, v in changes.items()}
    names = ", ".join(f"{name} = ?" for name in written)
    connection.execute(f"UPDATE drafts SET {names} WHERE id = ?", (*written.values(), draft_id))


def _idle(draft: dict) -> None:
    if draft["state"] == "made":
        raise Refused("This draft is already a use case")
    if draft["job"] or draft["state"] == "proposing":
        raise Refused("Claude is still working on this draft. Wait, or stop it.")


def opened(connection: sqlite3.Connection, draft_id: str) -> dict:
    draft = _known(connection, draft_id)
    _idle(draft)
    if draft["state"] != "open":
        raise Refused("Check the six messages first")
    return draft


def ceilings(writer: str) -> dict[str, float]:
    """The most one call can cost, by model, to write rows."""
    return dict.fromkeys(CLAUDE_WRITE_USD, 0.0) if writer == STAND_IN else dict(CLAUDE_WRITE_USD)


def _agreed(worst: float, max_usd: float) -> None:
    if abs(worst - max_usd) > CENT / 2:
        raise Refused(f"This can now cost up to ${worst:.2f}. Check it again.")


def _reserve(connection: sqlite3.Connection, writer: str, worst: float) -> str:
    entry, account = uuid.uuid4().hex, STAND_IN if writer == STAND_IN else "claude"
    ledger.reserve_question(connection, account=account, entry_id=entry, worst_usd=worst, kind=ledger.DRAFT)
    return entry


def propose(
    connection: sqlite3.Connection,
    *,
    sentence: str,
    model: str,
    max_usd: float,
    writer: str,
    trainer: str,
    again: str | None,
) -> Work:
    """Accepts a sentence. `again` is a draft whose proposal failed or doesn't suit: it is replaced."""
    sentence = " ".join(sentence.split())
    if not sentence:
        raise Refused("Write what your model should learn first")
    if len(sentence) > MAX_QUESTION_CHARS:
        raise Refused(f"A sentence holds at most {MAX_QUESTION_CHARS} characters")
    engine.check_writer(writer, trainer)
    worst = 0.0 if writer == STAND_IN else CLAUDE_ASK_USD[model]
    _agreed(worst, max_usd)
    if again is not None:
        before = _known(connection, again)
        _idle(before)
        if before["state"] == "open":
            raise Refused("This draft is already open. Start another one.")
    elif _count(connection) >= MAX_DRAFTS:
        raise Refused(f"The studio keeps {MAX_DRAFTS} drafts. Delete one first.")
    entry = _reserve(connection, writer, worst)
    draft_id = again or uuid.uuid4().hex
    if again is None:
        connection.execute(
            "INSERT INTO drafts (id, sentence, model, state, created_at) VALUES (?, ?, ?, 'proposing', ?)",
            (draft_id, sentence, model, now()),
        )
    _save(connection, draft_id, sentence=sentence, model=model, state="proposing", stop_requested=0, error="")
    return Work(draft=draft_id, part=IDEA, entry=entry, writer=writer, model=model, worst_usd=worst)


def ask_for_rows(
    connection: sqlite3.Connection,
    paths: Paths,
    draft_id: str,
    *,
    part: str,
    count: int,
    model: str,
    max_usd: float,
    writer: str,
    trainer: str,
) -> Work:
    """Accepts the writing of examples or of the test, once the most it can cost is agreed."""
    draft = opened(connection, draft_id)
    engine.check_writer(writer, trainer)
    if not 1 <= count <= MOST[part] - len(draft[part]):
        raise Refused(f"This part holds at most {MOST[part]} messages. It has {len(draft[part])}.")
    worst = calls_needed(count) * ceilings(writer)[model]
    _agreed(worst, max_usd)
    full = no_room(paths, trainer=trainer, method=STARTING_SETTINGS.method)
    if full:
        raise Refused(f"{full} Claude has written nothing.")
    entry = _reserve(connection, writer, worst)
    _save(connection, draft_id, job=part, wanted=count, stop_requested=0, error="")
    return Work(
        draft=draft_id, part=part, entry=entry, writer=writer, model=model, worst_usd=worst, count=count
    )


def carry_out(paths: Paths, work: Work, quitting: Callable[[], bool]) -> None:
    """Runs apart from the page, which can be closed. The draft says how it ended."""
    with session(paths.database) as connection:
        bill, began, error = Bill(), time.monotonic(), "Unexpected error in the studio"
        state = "failed" if work.part == IDEA else "open"

        def halted() -> bool:
            row = connection.execute(
                "SELECT stop_requested FROM drafts WHERE id = ?", (work.draft,)
            ).fetchone()
            return quitting() or bool(row["stop_requested"])

        try:
            state = (_proposal if work.part == IDEA else _rows)(connection, work, bill, halted)
            error = ""
        except Stopped:
            state, error = ("stopped" if work.part == IDEA else "open"), "You stopped Claude"
        except StudioError as problem:
            error = str(problem)
        finally:
            with transaction(connection):
                connection.execute(
                    """UPDATE drafts SET state = ?, job = '', error = ?, cost_usd = cost_usd + ?,
                       seconds = ? WHERE id = ?""",
                    (state, error, bill.spent, time.monotonic() - began, work.draft),
                )
                ledger.settle(connection, work.entry, spent_usd=bill.spent, note=bill.note)


def _paid(bill: Bill, most: float, call: Callable[[], ideas.Proposed]):
    try:
        reply = call()
    except claude_cli.ClaudeFailed as error:
        bill.spent, bill.note = bill.spent + error.cost_usd, "use case, failed"
        raise
    except BaseException:
        bill.spent, bill.note = bill.spent + most, "use case, real cost unknown"
        raise
    bill.spent += reply.cost_usd
    return reply


def _proposal(connection: sqlite3.Connection, work: Work, bill: Bill, halted: Callable[[], bool]) -> str:
    sentence = _known(connection, work.draft)["sentence"]
    folder = get_setting(connection, CONFIG_DIR_SETTING) or ""
    voice = ideas.VOICES[work.writer]
    said = _paid(
        bill,
        work.worst_usd,
        lambda: voice.propose(
            sentence, model=work.model, config_dir=folder, max_usd=work.worst_usd, should_stop=halted
        ),
    )
    found = ideas.checked(said.data)
    _save(connection, work.draft, idea=found.model_dump(), rules=[])
    return "free" if found.kind == "text" else "proposed"


def even_shares(names: list[str]) -> tuple[tuple[str, int], ...]:
    """Whole percents that add up to 100."""
    each, more = divmod(100, len(names))
    return tuple((name, each + (place < more)) for place, name in enumerate(names))


def instructions(idea: Idea, rules: list[str]) -> str:
    """What Claude follows to write a message and its answer. A use case keeps it for its later runs."""
    lines = [
        "You write training examples for a small language model. Each one is a message and its right answer.",
        f"The task: {idea.goal}",
        "",
    ]
    if idea.kind == "labels":
        lines.append("The answer is exactly one of these labels, and nothing else:")
        lines += [f"- {label.name}: {label.means}" for label in idea.labels]
        lines.append("The topic of an example is its label.")
    else:
        lines.append(
            'The answer is exactly {"tool": name, "arguments": {...}} on one line, and nothing else.'
        )
        lines.append("The tools:")
        for tool in idea.tools:
            said = [
                f"{a.name} ({a.kind}{', can be left out' if a.optional else ''}) {a.means}".strip()
                for a in tool.arguments
            ]
            lines.append(f"- {tool.name}: {tool.means}. Values: {', '.join(said) or 'none'}")
        lines.append("The topic of an example is its tool.")
    lines += ["", "Rules:", *(f"- {rule}" for rule in rules)]
    lines += [
        "- A rule covers only the messages it names. The others follow what each answer means.",
        "- One message, one right answer, with no doubt for someone who reads these rules.",
        "- The message alone must be enough to find the answer.",
        "- Vary the wording and the length. Real messages have detours, typos, politeness, useless details.",
        "- Don't name the answer in the message, unless a real person would.",
        "",
        "The person checked these messages and answers:",
        *(f"- {pair.message} → {pair.answer}" for pair in idea.pairs),
    ]
    return "\n".join(lines)


def sheet(draft: dict, part: str) -> Sheet:
    idea = Idea.model_validate(draft["idea"])
    longest = max(len(answer) for answer in idea.answers)
    return Sheet(
        id=f"{draft['id']}-{part}",
        instructions=instructions(idea, draft["rules"]),
        topics=even_shares(idea.answers),
        themes=tuple(idea.test_themes if part == TEST else idea.themes),
        languages=tuple(idea.languages),
        question_chars=ideas.MESSAGE_CHARS,
        answer_chars=longest if idea.kind == "labels" else TOOL_ANSWER_CHARS,
        baseline_examples=tuple((pair.message, pair.answer) for pair in idea.pairs),
    )


def _messages(draft: dict, *parts: str) -> list[str]:
    return [row["message"] for part in parts for row in draft[part]]


def _told(draft: dict, part: str) -> list[str]:
    """The messages Claude is asked not to repeat. Never one that the person added, and the test only for the
    test itself."""
    parts = (EXAMPLES, TEST) if part == TEST else (EXAMPLES,)
    return [row["message"] for name in parts for row in draft[name] if row["by"] != PERSON]


def _rows(connection: sqlite3.Connection, work: Work, bill: Bill, halted: Callable[[], bool]) -> str:
    folder, price = get_setting(connection, CONFIG_DIR_SETTING) or "", ceilings(work.writer)[work.model]
    calls = calls_needed(work.count)
    for call in range(calls):
        if halted():
            raise Stopped("You stopped Claude")
        draft = _known(connection, work.draft)
        own = sheet(draft, work.part)
        pairs = [message for message, _ in own.baseline_examples]
        earlier = _told(draft, work.part)
        done = len(draft[work.part]) + sum(draft["left_out"].get(work.part, {}).values())
        count = min(CLAUDE_EXAMPLES_PER_CALL, work.count - call * CLAUDE_EXAMPLES_PER_CALL)
        written = _paid(
            bill,
            price,
            lambda own=own, count=count, done=done, earlier=[*pairs, *earlier]: WRITERS[work.writer].write(
                own,
                call=done // CLAUDE_EXAMPLES_PER_CALL,
                count=count,
                focus="",
                earlier=earlier,
                model=work.model,
                config_dir=folder,
                max_usd=price,
                should_stop=halted,
            ),
        )
        _keep(connection, draft, work.part, written.examples)
    return "open"


def _keep(connection: sqlite3.Connection, draft: dict, part: str, written: list[dict]) -> None:
    """Adds the rows that pass. The test takes nothing close to another message; the examples, nothing close
    to the test."""
    idea = Idea.model_validate(draft["idea"])
    pairs = [pair.message for pair in idea.pairs]
    test = Seen.of(_messages(draft, TEST) + ([*pairs, *_messages(draft, EXAMPLES)] if part == TEST else []))
    known = {normalise(message) for message in [*pairs, *_messages(draft, EXAMPLES)]}
    rows, left = list(draft[part]), Counter(draft["left_out"].get(part, {}))
    number = max((row["id"] for row in rows), default=0)
    for row in written:
        message = row["question"].strip()
        try:
            answer = ideas.in_form(idea.shape, row["answer"])
        except StudioError:
            left[NOT_AN_ANSWER] += 1
            continue
        if test.close(message):
            left[CLOSE_TO_ANOTHER if part == TEST else CLOSE_TO_TEST] += 1
            continue
        if part == EXAMPLES and normalise(message) in known:
            left[REPEATED] += 1
            continue
        known.add(normalise(message))
        if part == TEST:
            test.add(message)
        number += 1
        rows.append(
            {
                "id": number,
                "message": message,
                "answer": answer,
                "topic": kind_of_answer(idea.shape, answer),
                "language": row["language"],
                "by": CLAUDE,
            }
        )
    left_out = {**draft["left_out"], part: dict(left)}
    changes = {part: rows, "left_out": left_out, **({"test_read": 0} if part == TEST else {})}
    _save(connection, draft["id"], **changes)


def open_draft(connection: sqlite3.Connection, draft_id: str, answers: list[str]) -> dict:
    """The person agrees with the six answers. Their choice for the doubtful one becomes a rule."""
    draft = _known(connection, draft_id)
    _idle(draft)
    if draft["state"] != "proposed":
        raise Refused("There is no proposal to open here")
    idea = Idea.model_validate(draft["idea"])
    if len(answers) != len(idea.pairs) or not all(answers):
        raise Refused("Choose an answer for each message first")
    given = [ideas.in_form(idea.shape, answer) for answer in answers]
    pairs = [pair.model_copy(update={"answer": a}) for pair, a in zip(idea.pairs, given, strict=True)]
    rules = [ideas.rule_of(idea, given[idea.doubtful.pair - 1])]
    changed = idea.model_copy(update={"pairs": pairs})
    _save(connection, draft_id, idea=changed.model_dump(), rules=rules, state="open", error="")
    return view(connection, draft_id)


def change(
    connection: sqlite3.Connection,
    draft_id: str,
    *,
    name: str,
    goal: str,
    rules: list[str],
    labels: list[dict] | None,
) -> dict:
    """What the person says their own way. Rows already written stay, so their answers must stay allowed."""
    draft = opened(connection, draft_id)
    kept = [rule.strip() for rule in rules if rule.strip()]
    if len(kept) > ideas.MOST_RULES or any(len(rule) > ideas.GOAL_CHARS for rule in kept):
        raise Refused(f"A use case holds {ideas.MOST_RULES} rules of {ideas.GOAL_CHARS} characters at most")
    held = {**draft["idea"], "name": name.strip(), "goal": goal.strip()}
    if labels is not None and held["kind"] == "labels":
        held["labels"] = [{"name": x["name"].strip(), "means": x["means"].strip()} for x in labels]
    try:
        idea = Idea.model_validate(held)
    except ValidationError as error:
        first = error.errors()[0]
        raise Refused(f"The {first['loc'][0]}: {first['msg'].lower()}") from error
    ideas.check_answers(idea)
    allowed = {answer for answer in idea.answers}
    used = [row["answer"] for part in (EXAMPLES, TEST) for row in draft[part]]
    gone = Counter(a for a in [*(p.answer for p in idea.pairs), *used] if a and a not in allowed)
    if idea.kind == "labels" and gone:
        label, count = gone.most_common(1)[0]
        raise Refused(f"{count} of the messages here answer with “{label}”. Keep it in the list.")
    changed = kept != draft["rules"] or held.get("labels") != draft["idea"].get("labels")
    unread = {"test_read": 0} if changed else {}
    _save(connection, draft_id, idea=idea.model_dump(), rules=kept, **unread)
    return view(connection, draft_id)


def correct(connection: sqlite3.Connection, draft_id: str, row_id: int, answer: str | None) -> dict:
    """Changes the answer of one test message, or takes the message out."""
    draft = opened(connection, draft_id)
    if row_id not in {row["id"] for row in draft[TEST]}:
        raise StudioError("There is no such message in the test")
    shape = Idea.model_validate(draft["idea"]).shape
    if answer is None:
        rows = [row for row in draft[TEST] if row["id"] != row_id]
    else:
        given = ideas.in_form(shape, answer)
        new = {"answer": given, "topic": kind_of_answer(shape, given)}
        rows = [{**row, **new} if row["id"] == row_id else row for row in draft[TEST]]
    _save(connection, draft_id, test=rows)
    return view(connection, draft_id)


def add_own(connection: sqlite3.Connection, draft_id: str, text: str) -> dict:
    """Real messages of the person, one per line. They have no answer until the person chooses one."""
    draft = opened(connection, draft_id)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        raise Refused("Paste at least one message, one per line")
    if len(draft[TEST]) + len(lines) > MOST[TEST]:
        raise Refused(f"A test holds at most {MOST[TEST]} messages. It has {len(draft[TEST])}.")
    long = next((line for line in lines if len(line) > ideas.MESSAGE_CHARS), None)
    if long:
        raise Refused(
            f"A message has at most {ideas.MESSAGE_CHARS} characters. This one is longer: {long[:60]}…"
        )
    seen, rows = Seen.of(_messages(draft, TEST)), list(draft[TEST])
    number = max((row["id"] for row in rows), default=0)
    left = Counter(draft["left_out"].get(TEST, {}))
    for line in lines:
        if seen.close(line):
            left[CLOSE_TO_ANOTHER] += 1
            continue
        seen.add(line)
        number += 1
        rows.append({"id": number, "message": line, "answer": "", "topic": "", "language": "", "by": PERSON})
    left_out = {**draft["left_out"], TEST: dict(left)}
    _save(connection, draft_id, test=rows, left_out=left_out, test_read=0)
    return view(connection, draft_id)


def mark_read(connection: sqlite3.Connection, draft_id: str) -> dict:
    draft = opened(connection, draft_id)
    if not draft[TEST] or not all(row["answer"] for row in draft[TEST]):
        raise Refused("Choose an answer for each message first")
    _save(connection, draft_id, test_read=1)
    return view(connection, draft_id)


def stop(connection: sqlite3.Connection, draft_id: str) -> dict:
    _known(connection, draft_id)
    connection.execute(
        "UPDATE drafts SET stop_requested = 1 WHERE id = ? AND (state = 'proposing' OR job != '')",
        (draft_id,),
    )
    return view(connection, draft_id)


def delete(connection: sqlite3.Connection, draft_id: str) -> None:
    _idle(_known(connection, draft_id))
    connection.execute("DELETE FROM drafts WHERE id = ?", (draft_id,))


def close_lost(connection: sqlite3.Connection) -> None:
    connection.execute("UPDATE drafts SET state = 'failed', error = ? WHERE state = 'proposing'", (LOST,))
    connection.execute("UPDATE drafts SET job = '', error = ? WHERE job != ''", (LOST,))


def _count(connection: sqlite3.Connection) -> int:
    return connection.execute("SELECT COUNT(*) AS n FROM drafts WHERE state != 'made'").fetchone()["n"]


def listed(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute(
        """SELECT id, sentence, state, job, created_at, COALESCE(json_extract(idea, '$.name'), '') AS name
           FROM drafts WHERE state != 'made' ORDER BY created_at DESC"""
    ).fetchall()
    return [dict(row) for row in rows]


def view(connection: sqlite3.Connection, draft_id: str) -> dict:
    """A draft as the page shows it. The examples are only counted: they are read once the use case exists."""
    draft = _known(connection, draft_id)
    idea, kept = draft["idea"], ("id", "sentence", "model", "state", "job", "wanted", "error", "project")
    proposal = idea and {
        **{name: idea[name] for name in ("kind", "missing", "name", "goal", "labels", "tools", "languages")},
        "pairs": idea["pairs"],
        "doubtful": idea["doubtful"],
        "answers": Idea.model_validate(idea).answers,
    }
    return {
        **{name: draft[name] for name in (*kept, "cost_usd", "seconds", "rules", "left_out", "created_at")},
        "test_read": bool(draft["test_read"]),
        "proposal": proposal,
        "examples": len(draft[EXAMPLES]),
        "latest": draft[EXAMPLES][-3:],
        "test": draft[TEST],
        "most": MOST,
    }
