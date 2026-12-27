"""A draft becomes a use case: its folder with a test, then its examples, which wait for approval."""

from __future__ import annotations

import shutil
import sqlite3

from studio import examples
from studio.config import Paths
from studio.db import dumps, now, transaction
from studio.drafts import desk
from studio.drafts.idea import MESSAGE_CHARS, Idea
from studio.errors import Refused
from studio.limits import LEAST_TEST, MIN_TRAIN_EXAMPLES, SHORT_TOKENS
from studio.projects import load_project
from studio.traces import usecase

DEFAULT_EXAMPLES = 200
NAMED = "Written test"


SAME_AUTHOR = "Claude wrote the examples and the test: real messages may score lower."


def _note(rows: list[dict]) -> str:
    own = sum(row["by"] == desk.PERSON for row in rows)
    written = len(rows) - own
    parts = []
    if written:
        parts.append(f"{written} messages written by Claude, in situations that the examples never use")
    if own:
        parts.append(f"{own} real ones that you added")
    return f"{' and '.join(parts)}. You read their answers."


def refusal(draft: dict) -> str:
    """What is missing before the use case can exist, or nothing."""
    if len(draft["examples"]) < MIN_TRAIN_EXAMPLES:
        held = len(draft["examples"])
        return f"A use case needs at least {MIN_TRAIN_EXAMPLES} examples. This draft has {held}."
    if len(draft["test"]) < LEAST_TEST:
        return f"A test needs at least {LEAST_TEST} messages. This one has {len(draft['test'])}."
    if not draft["test_read"]:
        return "Read the test first: its answers decide every score"
    return ""


def create(connection: sqlite3.Connection, paths: Paths, draft_id: str, *, writer: str) -> dict:
    draft = desk.opened(connection, draft_id)
    refused = refusal(draft)
    if refused:
        raise Refused(refused)
    idea = Idea.model_validate(draft["idea"])
    rules = " ".join(draft["rules"])
    pairs = [(pair.message, pair.answer) for pair in idea.pairs]
    learnt = [
        *({"message": m, "answer": a, "topic": usecase.kind_of_answer(idea.shape, a)} for m, a in pairs),
        *draft["examples"],
    ]
    shape = usecase.with_usual_values(idea.shape, [row["answer"] for row in learnt])
    own = desk.sheet(draft, desk.EXAMPLES)
    with usecase.new_folder(paths, idea.name) as (folder, project_id):
        usecase.save(
            folder,
            shape,
            name=idea.name,
            goal=idea.goal,
            about={},
            writing={
                "examples": DEFAULT_EXAMPLES,
                "languages": list(own.languages),
                "instructions": own.instructions,
                "themes": list(own.themes),
                "topics": [
                    {"name": name, "label": name, "share": share, "exact": True} for name, share in own.topics
                ],
            },
            question_chars=MESSAGE_CHARS,
            tokens=SHORT_TOKENS,
            system=usecase.short_prompt(shape),
            prompt=usecase.long_prompt(shape, f"{idea.goal} {rules}".strip()),
            shown=usecase.every_kind(
                shape, pairs, [(row["message"], row["answer"]) for row in draft["examples"]]
            ),
            learnt=[row["answer"] for row in learnt],
            test=[{"prompt": row["message"], "reference": row["answer"]} for row in draft["test"]],
            source="the test",
            test_name=NAMED,
            note=_note(draft["test"]),
            caution=SAME_AUTHOR if any(row["by"] != desk.PERSON for row in draft["test"]) else "",
        )
    try:
        project = load_project(paths.own_projects, project_id)
        batch = f"draft-{draft_id}"
        rows = [
            {
                "question": row["message"],
                "answer": row["answer"],
                "language": row.get("language", ""),
                "topic": row["topic"],
            }
            for row in learnt
        ]
        with transaction(connection):
            connection.execute(
                "INSERT INTO batches VALUES (?, ?, NULL, NULL, ?, ?, ?, 0, ?, ?, ?)",
                (
                    batch,
                    project_id,
                    writer,
                    draft["model"],
                    own.instructions,
                    len(rows),
                    draft["cost_usd"],
                    now(),
                ),
            )
            examples.add(connection, project_id, batch_id=batch, source=writer, rows=rows)
            checked = examples.recheck(connection, project, writer=writer)
            connection.execute(
                "UPDATE drafts SET state = 'made', project = ?, examples = ?, test = ? WHERE id = ?",
                (project_id, dumps([]), dumps([]), draft_id),
            )
    except BaseException:
        shutil.rmtree(paths.own_projects / project_id)
        raise
    return {"project": project_id, "added": len(rows), "test": len(draft["test"]), **checked}
