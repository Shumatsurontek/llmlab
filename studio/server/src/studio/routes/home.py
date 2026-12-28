"""The first page, and the ceiling of a run before it starts."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import FastAPI, Query

from studio import (
    architecture,
    catalogue,
    chat,
    claude_cli,
    engine,
    estimate,
    examples,
    ledger,
    library,
    measure,
    patience,
    saphira,
    together,
)
from studio import limits as bounds
from studio.benchmarks import desk as benchmark_desk
from studio.benchmarks import offered
from studio.benchmarks import results as benchmark_results
from studio.config import PREVIEW_OFF, Paths, previewing, training_off
from studio.games import desk as games
from studio.pipeline.writing import claude_uses
from studio.projects import Project, list_projects
from studio.routes.bodies import AskedSettings, ClaudeModel, Database
from studio.settings import STARTING_SETTINGS
from studio.steps import STEPS
from studio.trainer import Trainer
from studio.writer import WRITERS, writer_of

MODAL_BUDGET_PAGE = "https://modal.com/settings/usage"


def add(
    app: FastAPI, paths: Paths, trainer: Trainer, health: engine.Health, use_case: Callable[[str], Project]
) -> None:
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
                    "is_goal": bool(p.aim),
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
                    "game": library.game_of(p),
                    "judge": measure.reader_name(p),
                    "form": p.form.name,
                    "judged": p.judged,
                    "ruled": p.ruled,
                    "judge_check": p.check,
                    "judge_refusal": p.judge_refusal,
                    "stays_here": p.stays_here,
                    "writable": p.writable,
                    "source": p.source,
                    "suggested_benchmarks": p.suggested_benchmarks,
                    "variants": p.labels | {measure.TRAINED: measure.TRAINED_LABEL},
                    "default_examples": p.default_examples,
                    "message_chars": chat.message_chars(p),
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
                    "architecture": architecture.of(catalogue.model(entry["id"])),
                    "estimates": estimate.typical(
                        earlier,
                        model=entry["id"],
                        examples=projects[0].default_examples,
                        settings=STARTING_SETTINGS,
                        system=projects[0].training_prompt,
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
                    "held_by": engine.held_by(connection, row["id"]),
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
        chosen = use_case(project)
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
                    system=chosen.training_prompt,
                    like=held,
                    most_tokens=chosen.most_tokens,
                )
                for entry in catalogue.MODELS
            },
            "checks": {
                "always": benchmark_results.always(paths.projects, chosen),
                "instead": benchmark_desk.answers_instead(chosen),
                "offered": {
                    entry.id: benchmark_desk.offers(connection, paths, entry.id, chosen)
                    for entry in catalogue.MODELS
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
