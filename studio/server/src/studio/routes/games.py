"""The crafting game."""

from __future__ import annotations

from fastapi import FastAPI

from studio.config import Paths
from studio.games import desk as games
from studio.routes.bodies import Body, Database, GamesToLearn


def add(app: FastAPI, paths: Paths) -> None:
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

    @app.post("/api/games/{game_id}/use-case")
    def learn_from_games(game_id: str, body: GamesToLearn, connection: Database) -> dict:
        return games.make_use_case(connection, paths, game_id, body.games)

    @app.post("/api/games/{game_id}/version")
    def add_version(game_id: str, _: Body) -> dict:
        return games.add_version(paths, game_id)

    @app.delete("/api/games/{game_id}/version")
    def remove_version(game_id: str) -> dict:
        return games.remove_version(paths, game_id)
