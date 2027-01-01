"""The versions of a use case, their measures and their data."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from fastapi import FastAPI, Response

from studio import activations, engine, examples, inside, library, longer, mistakes
from studio.benchmarks import desk as benchmark_desk
from studio.benchmarks.kept import Kept
from studio.config import Paths
from studio.projects import Project
from studio.routes.bodies import Body, Database, MoreChecks, Reading
from studio.trainer import Trainer


def add(
    app: FastAPI,
    paths: Paths,
    trainer: Trainer,
    kept: Kept,
    use_case: Callable[[str], Project],
    owner: Callable,
) -> None:
    @app.get("/api/projects/{project_id}/benchmark")
    def benchmark(project_id: str, connection: Database) -> Response:
        return Response(kept.benchmark(connection, use_case(project_id)), media_type="application/json")

    @app.get("/api/projects/{project_id}/longer-answers")
    def read_longer_answers(project_id: str, connection: Database) -> dict | None:
        return longer.view(connection, paths, trainer, use_case(project_id))

    @app.post("/api/projects/{project_id}/longer-answers")
    def ask_longer_answers(project_id: str, _: Body, connection: Database) -> dict | None:
        project = use_case(project_id)
        longer.ask(connection, paths, trainer, project)
        return longer.view(connection, paths, trainer, project)

    @app.post("/api/projects/{project_id}/longer-answers/stop")
    def stop_longer_answers(project_id: str, _: Body, connection: Database) -> dict | None:
        project = use_case(project_id)
        longer.stop(connection, project)
        return longer.view(connection, paths, trainer, project)

    @app.get("/api/projects/{project_id}/models")
    def models(project_id: str, connection: Database) -> dict:
        return {"models": library.models(connection, paths, use_case(project_id))}

    @app.get("/api/projects/{project_id}/versions")
    def versions(project_id: str, connection: Database, on: str, data: int | None = None) -> dict:
        project = use_case(project_id)
        return library.versions(connection, paths, project, on=on, data_version=data)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/model/prompt")
    def add_prompt(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        return library.add_prompt(connection, paths, owner(connection, pipeline_id), pipeline_id, loop)

    @app.get("/api/pipelines/{pipeline_id}/loops/{loop}/mistakes")
    def read_mistakes(pipeline_id: str, loop: int, connection: Database) -> dict:
        project = owner(connection, pipeline_id)
        return mistakes.offer(connection, paths, trainer.name, project, pipeline_id, loop)

    @app.post("/api/pipelines/{pipeline_id}/loops/{loop}/mistakes")
    def learn_from_mistakes(pipeline_id: str, loop: int, _: Body, connection: Database) -> dict:
        project = owner(connection, pipeline_id)
        return {"id": engine.learn_from_mistakes(connection, paths, trainer, project, (pipeline_id, loop))}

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
        return library.data(connection, use_case(project_id))

    @app.get("/api/projects/{project_id}/data/{version}")
    def data_version(project_id: str, version: int, connection: Database) -> dict:
        return library.data_version(connection, use_case(project_id), version)

    @app.get("/api/projects/{project_id}/examples")
    def list_examples(project_id: str, writer: Literal["claude", "stand-in"], connection: Database) -> dict:
        rows = examples.pool(connection, use_case(project_id).id, writer=writer, status=None)
        batches = connection.execute(
            """SELECT id, writer, model, prompt, calls, received, cost_usd, created_at FROM batches
               WHERE project = ? ORDER BY created_at DESC""",
            (project_id,),
        ).fetchall()
        return {"examples": rows, "batches": [dict(row) for row in batches]}
