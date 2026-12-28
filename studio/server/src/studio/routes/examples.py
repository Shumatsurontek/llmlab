"""The prompts before training, and the changes to the examples."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI

from studio import catalogue, examples, goals, other_prompts, prompt_check
from studio.changes import desk as change_desk
from studio.config import Paths
from studio.db import now, transaction
from studio.projects import Project
from studio.routes.bodies import Body, ChangeAgreed, ChangeAsked, Database, ExampleEdit, Import, PromptsAsked
from studio.trainer import Trainer
from studio.writer import writer_of


def add(
    app: FastAPI, paths: Paths, trainer: Trainer, use_case: Callable[[str], Project], start_drafting: Callable
) -> None:
    @app.get("/api/projects/{project_id}/prompts")
    def read_prompts(project_id: str, model: str, connection: Database) -> dict:
        project = use_case(project_id)
        return prompt_check.view(connection, paths, trainer, project, model)

    @app.post("/api/projects/{project_id}/prompts")
    def measure_prompts(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        project = use_case(project_id)
        prompt_check.ask(connection, paths, trainer, project, body.model)
        return prompt_check.view(connection, paths, trainer, project, body.model)

    @app.post("/api/projects/{project_id}/prompts/stop")
    def stop_prompts(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        project = use_case(project_id)
        prompt_check.stop(connection, project, body.model)
        return prompt_check.view(connection, paths, trainer, project, body.model)

    @app.get("/api/projects/{project_id}/other-prompts")
    def read_other_prompts(project_id: str, model: str, connection: Database) -> dict:
        catalogue.model(model)
        return other_prompts.view(connection, use_case(project_id), model)

    @app.post("/api/projects/{project_id}/other-prompts")
    def score_other_prompts(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        project = use_case(project_id)
        other_prompts.go_on(connection, paths, trainer, project, body.model)
        return other_prompts.view(connection, project, body.model)

    @app.post("/api/projects/{project_id}/other-prompts/stop")
    def stop_other_prompts(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        project = use_case(project_id)
        other_prompts.stop(connection, project, body.model)
        return other_prompts.view(connection, project, body.model)

    @app.get("/api/goals")
    def read_goals(model: str, connection: Database) -> dict:
        return goals.view(connection, paths, trainer, model)

    @app.post("/api/goals/{project_id}/measure")
    def measure_goal(project_id: str, body: PromptsAsked, connection: Database) -> dict:
        goals.measure_start(connection, paths, trainer, use_case(project_id), body.model)
        return goals.view(connection, paths, trainer, body.model)

    @app.post("/api/goals/{project_id}/examples")
    def goal_examples(project_id: str, _: Body, connection: Database) -> dict:
        return {"added": goals.bring_examples(connection, trainer, use_case(project_id))}

    @app.get("/api/projects/{project_id}/next-set")
    def next_set(project_id: str, connection: Database) -> dict:
        project = use_case(project_id)
        return change_desk.next_set(connection, project, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes")
    def ask_for_change(project_id: str, body: ChangeAsked, connection: Database) -> dict:
        project, writer = use_case(project_id), writer_of(trainer.name)
        work = change_desk.ask(connection, project, **body.model_dump(), writer=writer, trainer=trainer.name)
        start_drafting(work)
        return change_desk.view(connection, project, work.change, writer=writer)

    @app.get("/api/projects/{project_id}/changes/{change_id}")
    def one_change(project_id: str, change_id: str, connection: Database) -> dict:
        project = use_case(project_id)
        return change_desk.view(connection, project, change_id, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes/{change_id}/apply")
    def apply_change(project_id: str, change_id: str, body: ChangeAgreed, connection: Database) -> dict:
        project = use_case(project_id)
        return change_desk.apply(connection, project, change_id, sha=body.sha, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes/{change_id}/undo")
    def undo_change(project_id: str, change_id: str, _: Body, connection: Database) -> dict:
        project = use_case(project_id)
        return change_desk.undo(connection, project, change_id, writer=writer_of(trainer.name))

    @app.post("/api/projects/{project_id}/changes/{change_id}/stop")
    def stop_change(project_id: str, change_id: str, _: Body, connection: Database) -> dict:
        project = use_case(project_id)
        return change_desk.stop(connection, project, change_id, writer=writer_of(trainer.name))

    @app.patch("/api/projects/{project_id}/examples/{example_id}")
    def edit_example(project_id: str, example_id: int, body: ExampleEdit, connection: Database) -> dict:
        project = use_case(project_id)
        return examples.edit(connection, project, example_id, **body.model_dump())

    @app.post("/api/projects/{project_id}/import")
    def import_examples(project_id: str, body: Import, connection: Database) -> dict:
        project = use_case(project_id)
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
        project = use_case(project_id)
        return examples.add_starters(connection, project, writer=writer_of(trainer.name))
