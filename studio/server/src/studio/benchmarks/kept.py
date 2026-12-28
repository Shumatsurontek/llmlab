"""The benchmark of each use case, kept as the page reads it until something it depends on changes."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from fastapi.responses import JSONResponse

from studio import library, longer
from studio.config import Paths
from studio.db import connect
from studio.projects import Project
from studio.trainer import Trainer

MOST_KEPT = 8
MODEL_FILES = ("models/*.gguf", "pipelines/*/*/*.gguf", "pipelines/*/*/adapter", "pipelines/*/*/adapter/*")


class Kept:
    """What is kept counts only while the use case, its rules, the database and the model files are the same.
    They are read before the work, so a change during the work makes the next page do it again."""

    def __init__(self, paths: Paths, trainer: Trainer) -> None:
        self.paths, self.trainer, self.lock, self.watch = paths, trainer, threading.Lock(), None
        self.held: dict[str, tuple[float, Project, tuple, bytes]] = {}

    def benchmark(self, connection: sqlite3.Connection, project: Project) -> bytes:
        """Pages that ask together share the first answer whose work began after they asked."""
        asked = time.monotonic()
        with self.lock:
            changes = self._changes()
            held = self.held.pop(project.id, None)
            if held is None or held[1] != project or (held[2] != changes and held[0] < asked):
                began = time.monotonic()
                told = library.benchmark(connection, self.paths, project)
                again = longer.view(connection, self.paths, self.trainer, project)
                held = (began, project, changes, JSONResponse({**told, "longer": again}).body)
            self.held[project.id] = held
            if len(self.held) > MOST_KEPT:
                del self.held[next(iter(self.held))]
            return held[3]

    def _changes(self) -> tuple:
        """SQLite counts what other connections write, only for a connection that stays open."""
        if self.watch is None:
            self.watch = connect(self.paths.database)
        files = [_state(path) for pattern in MODEL_FILES for path in self.paths.home.glob(pattern)]
        return self.watch.execute("PRAGMA data_version").fetchone()[0], sorted(files)

    def close(self) -> None:
        with self.lock:
            if self.watch is not None:
                self.watch.close()
            self.watch = None
            self.held.clear()


def _state(path: Path) -> tuple[str, int, int]:
    try:
        now = path.stat()
    except FileNotFoundError:
        return str(path), 0, 0
    return str(path), now.st_mtime_ns, now.st_size
