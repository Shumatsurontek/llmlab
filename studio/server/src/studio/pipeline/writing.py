"""The examples: written, checked, approved."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from typing import Any

from studio import claude_cli, copies, examples, ledger, llama
from studio.config import previewing
from studio.db import now, transaction
from studio.errors import Skipped, StepFailed, Stopped, Waiting
from studio.limits import (
    CLAUDE_EXAMPLES_PER_CALL,
    CLAUDE_ITEMS_PER_READING,
    CLAUDE_MAX_CALLS_PER_BATCH,
    CLAUDE_READ_USD,
    CLAUDE_WRITE_USD,
    MIN_TRAIN_EXAMPLES,
)
from studio.pilot import MAX_NEW_EXAMPLES
from studio.pipeline.context import Context, requested
from studio.pipeline.jobs import no_room
from studio.reader import READERS, riddles
from studio.writer import WRITERS, calls_needed


def _claude_calls(*, new_examples: int, waiting: int) -> tuple[int, int]:
    """Calls that write, then calls that read: false answers, meanings, and one proposal."""
    readings = -(-(new_examples + waiting) // CLAUDE_ITEMS_PER_READING)
    return calls_needed(new_examples), 2 * (readings + 1) + 1


def claude_uses(
    *,
    new_examples: int,
    max_loops: int,
    writer: str,
    writer_model: str,
    pilot_model: str,
    waiting: int,
) -> dict[str, float]:
    """The most that Claude can cost over the whole pipeline, by what it is for. `waiting` examples were
    imported and never read. Checks keep an amount for examples that a person adds during the run."""
    uses = {"writing": 0.0, "checking": 0.0, "proposing": 0.0}
    if writer == examples.STAND_IN or (previewing() and new_examples == waiting == 0 and max_loops == 1):
        return uses
    for loop in range(1, max_loops + 1):
        written, read = _claude_calls(
            new_examples=new_examples if loop == 1 else MAX_NEW_EXAMPLES, waiting=waiting if loop == 1 else 0
        )
        uses["writing"] += written * CLAUDE_WRITE_USD[writer_model]
        uses["checking"] += (read - 1) * CLAUDE_READ_USD[pilot_model]
        uses["proposing"] += CLAUDE_READ_USD[pilot_model]
    return uses


def claude_ceiling(**asked) -> float:
    return round(sum(claude_uses(**asked).values()), 2)


def affordable(
    connection: sqlite3.Connection,
    *,
    wanted: int,
    left: float,
    project: str,
    writer: str,
    writer_model: str,
    pilot_model: str,
) -> tuple[int, float]:
    """The most new examples, up to `wanted`, whose worst cost fits in what is left, and that cost."""
    waiting = examples.unchecked(connection, project, writer=writer)
    groups = range(wanted - wanted % -CLAUDE_EXAMPLES_PER_CALL, -1, -CLAUDE_EXAMPLES_PER_CALL)
    assert len(groups) <= CLAUDE_MAX_CALLS_PER_BATCH + 2, f"{wanted} examples need too many calls"
    count, worst = 0, 0.0
    for group in groups:
        count = min(group, wanted)
        worst = claude_ceiling(
            new_examples=count,
            max_loops=1,
            writer=writer,
            writer_model=writer_model,
            pilot_model=pilot_model,
            waiting=waiting,
        )
        if worst <= left + 1e-9:
            break
    return count, worst


def _account(context: Context) -> str:
    return "stand-in" if context.writer == examples.STAND_IN else "claude"


def _claude(
    context: Context, model: str, note: str, prices: dict[str, float], call: Callable[[float], Any]
) -> Any:
    """Refuses a call that could pass the pipeline's ceiling, and records what every call cost."""
    account = _account(context)
    limit = 0.0 if account == "stand-in" else prices[model]
    loops = range(1, context.loop + 1)
    spent = sum(ledger.loop_spent(context.connection, context.id, loop, (account,)) for loop in loops)
    allowed = context.config["claude_ceiling_usd"]
    if spent + limit > allowed + 1e-9:
        raise StepFailed(f"Claude has used ${spent:.2f} of the ${allowed:.2f} you allowed for this run")

    def charge(spent_usd: float, why: str) -> None:
        ledger.record_claude(
            context.connection,
            account=account,
            entry_id=uuid.uuid4().hex,
            pipeline_id=context.id,
            loop=context.loop,
            step=context.step,
            ceiling_usd=limit,
            spent_usd=spent_usd,
            note=why,
        )

    try:
        reply = call(limit)
    except claude_cli.ClaudeFailed as error:
        charge(error.cost_usd, f"{note}, failed")
        raise
    except Stopped:
        charge(limit, f"{note}, stopped, real cost unknown")
        raise
    charge(reply.cost_usd, note)
    return reply


def write(context: Context) -> dict:
    wanted = requested(context)
    count = wanted["new_examples"]
    if count == 0:
        raise Skipped("No new examples asked for", {})
    calls = calls_needed(count)
    assert calls <= CLAUDE_MAX_CALLS_PER_BATCH, f"{count} examples need {calls} calls"
    writer, model = WRITERS[context.writer], context.config["writer_model"]
    batch_id = f"{context.id}-{context.loop}"
    context.save_inputs({"examples": count, "calls": calls, "model": model, "focus": wanted["focus"]})
    context.connection.execute(
        "INSERT OR IGNORE INTO batches VALUES (?, ?, ?, ?, ?, ?, '', 0, 0, 0, ?)",
        (batch_id, context.project.id, context.id, context.loop, writer.name, model, now()),
    )
    batch = dict(context.connection.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())
    for call in range(batch["calls"], calls):
        if context.should_stop():
            raise Stopped("You stopped the run")
        full = no_room(context.paths, trainer=context.trainer.name, method=wanted["settings"]["method"])
        if full:
            raise StepFailed(f"{full} Claude has written nothing more.")
        earlier = [
            row["question"]
            for row in examples.pool(
                context.connection, context.project.id, writer=context.writer, status=None
            )
            if row["status"] != "rejected"
        ]
        share = min(CLAUDE_EXAMPLES_PER_CALL, count - call * CLAUDE_EXAMPLES_PER_CALL)
        written = _claude(
            context,
            model,
            "examples",
            CLAUDE_WRITE_USD,
            lambda limit, call=call, share=share, earlier=earlier: writer.write(
                context.project,
                call=(context.loop - 1) * CLAUDE_MAX_CALLS_PER_BATCH + call,
                count=share,
                focus=wanted["focus"],
                earlier=earlier,
                model=model,
                config_dir=context.claude_dir(),
                max_usd=limit,
                should_stop=context.should_stop,
            ),
        )
        with transaction(context.connection):
            examples.add(
                context.connection,
                context.project.id,
                batch_id=batch_id,
                source=writer.name,
                rows=written.examples,
            )
            context.connection.execute(
                """UPDATE batches SET calls = calls + 1, received = received + ?, cost_usd = cost_usd + ?,
                   model = ?, prompt = prompt || ? WHERE id = ?""",
                (
                    len(written.examples),
                    written.cost_usd,
                    written.model,
                    f"Call {call + 1}\n{written.prompt}\n\n",
                    batch_id,
                ),
            )
            context.emit(
                "progress", done=call + 1, total=calls, latest=written.examples[:3], model=written.model
            )
    batch = dict(context.connection.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone())
    return {
        "received": batch["received"],
        "calls": batch["calls"],
        "model": batch["model"],
        "batch": batch_id,
    }


def _review(context: Context) -> None:
    """Compares each new message with the tests on this Mac, then asks Claude which answers are false."""
    rows = examples.unreviewed(context.connection, context.project.id, writer=context.writer)
    if not rows:
        return
    repeated = [""] * len(rows)
    if not context.project.judged:
        context.emit("log", line="Code compares each answer with the right answers of the tests.")
    elif context.trainer.name == "fake":
        context.emit("log", line="Simulation: messages are compared with the tests by their letters only.")
    else:
        problem = context.trainer.unavailable("mac")
        if problem:
            raise StepFailed(problem)
        context.emit("phase", name="Comparing with the tests, on this Mac")
        context.folder.mkdir(parents=True, exist_ok=True)
        repeated = copies.find(
            context.project,
            [row["question"] for row in rows],
            folder=context.folder,
            mark=llama.mark_of(context.paths.home),
            send=context.emit,
            progress=lambda done: context.emit("progress", done=done, total=len(rows)),
            should_stop=context.should_stop,
        )
    model, reader = context.config["pilot_model"], READERS[context.writer]
    context.emit("phase", name="Looking for false answers")
    trusted = context.project.stays_here
    known = [index for index, row in enumerate(rows) if trusted or examples.from_code(row)]
    with transaction(context.connection):
        examples.save_review(
            context.connection,
            [rows[index] for index in known],
            [repeated[index] for index in known],
            [""] * len(known),
        )
    kept = [index for index in range(len(rows)) if index not in set(known)]
    rows, repeated = [rows[index] for index in kept], [repeated[index] for index in kept]
    for start in range(0, len(rows), CLAUDE_ITEMS_PER_READING):
        part = rows[start : start + CLAUDE_ITEMS_PER_READING]
        review = _claude(
            context,
            model,
            "false answers",
            CLAUDE_READ_USD,
            lambda limit, part=part: reader.review(
                part,
                model=model,
                config_dir=context.claude_dir(),
                max_usd=limit,
                should_stop=context.should_stop,
            ),
        )
        wrong = [review.wrong.get(index, "") for index in range(len(part))]
        with transaction(context.connection):
            examples.save_review(context.connection, part, repeated[start : start + len(part)], wrong)


def _guess(context: Context) -> None:
    """Drops an example when a reader of its answer alone can't find its meaning among four."""
    unread, others = examples.unread(context.connection, context.project.id, writer=context.writer)
    items = riddles(unread, others) if context.project.judged else []
    model, reader = context.config["pilot_model"], READERS[context.writer]
    if items:
        context.emit("phase", name="Guessing each meaning from the answer alone")
    for start in range(0, len(items), CLAUDE_ITEMS_PER_READING):
        part = items[start : start + CLAUDE_ITEMS_PER_READING]
        guesses = _claude(
            context,
            model,
            "meanings",
            CLAUDE_READ_USD,
            lambda limit, part=part: reader.guess(
                part,
                model=model,
                config_dir=context.claude_dir(),
                max_usd=limit,
                should_stop=context.should_stop,
            ),
        )
        clear = {
            item["id"]: chosen == item["right"] for item, chosen in zip(part, guesses.chosen, strict=True)
        }
        with transaction(context.connection):
            examples.save_guesses(context.connection, clear)


def check(context: Context) -> dict:
    context.save_inputs({"test_questions": len(context.project.test_prompts())})
    _review(context)
    _guess(context)
    with transaction(context.connection):
        counts = examples.recheck(context.connection, context.project, writer=context.writer)
    kept = examples.pool(context.connection, context.project.id, writer=context.writer, status=None)
    rows = [row for row in kept if row["status"] != "rejected" and not row["problems"]]
    return {
        **counts,
        "notices": context.project.notices(rows) if rows else [],
        "balance": examples.balance(rows),
    }


def approve(context: Context) -> dict:
    connection, project, writer = context.connection, context.project, context.writer
    pending = examples.pool(connection, project.id, writer=writer, status="pending")
    approved = examples.pool(connection, project.id, writer=writer, status="approved")
    if context.decision is None and (pending or len(approved) < MIN_TRAIN_EXAMPLES):
        raise Waiting({"pending": len(pending), "approved": len(approved)})
    counts = {"approved_now": 0, "left_out": 0}
    if context.decision is not None:
        _review(context)
        _guess(context)
        with transaction(connection):
            counts = examples.approve_clean(connection, project, writer=writer, by=context.decision["by"])
    data = examples.freeze(connection, project, writer=writer, folder=context.folder)
    outputs = {**counts, **data}
    if data["train"] < MIN_TRAIN_EXAMPLES or data["validation"] < 1:
        raise Waiting(
            {
                "pending": 0,
                "approved": data["train"] + data["validation"],
                "blocked": f"Training needs {MIN_TRAIN_EXAMPLES} approved examples "
                f"and one kept for validation. There are {data['train']} and {data['validation']}.",
            }
        )
    if context.decision is None:
        raise Skipped("No new examples to read", outputs)
    return outputs
