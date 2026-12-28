"""Asks one question to one set-up of the model of a finished loop, on this Mac."""

from __future__ import annotations

import random
import threading
import time
from pathlib import Path

from studio import catalogue, llama, measure
from studio.errors import Refused, StudioError
from studio.limits import CHAT_MODEL_IDLE_SECONDS, CHAT_MODEL_LIFE_SECONDS, CHAT_MODELS_LOADED, MAX_CHAT_CHARS
from studio.pipeline.context import Context
from studio.projects import Project
from studio.trainer.fake_gpu import SKILLS, attempt

IDLE_CHECK_SECONDS = 15


class ModelPool:
    """Keeps the models of the current chat in memory, and frees them when nobody talks to them."""

    def __init__(self) -> None:
        self._servers: dict[Path, tuple[llama.LlamaServer, float]] = {}
        self._lock = threading.Lock()
        self._sweeper: threading.Thread | None = None

    def get(self, model: Path, log: Path, mark: str) -> llama.LlamaServer:
        with self._lock:
            held = self._servers.pop(model, None)
            if held is None or not held[0].running():
                while len(self._servers) >= CHAT_MODELS_LOADED:
                    oldest = min(self._servers, key=lambda path: self._servers[path][1])
                    self._servers.pop(oldest)[0].close()
                server = llama.LlamaServer(
                    llama.binary(), model, life_seconds=CHAT_MODEL_LIFE_SECONDS, log=log, mark=mark
                )
            else:
                server = held[0]
            self._servers[model] = (server, time.monotonic())
            if self._sweeper is None:
                self._sweeper = threading.Thread(target=self._sweep, daemon=True)
                self._sweeper.start()
            return server

    def _sweep(self) -> None:
        while True:
            time.sleep(IDLE_CHECK_SECONDS)
            with self._lock:
                for model, (server, used) in list(self._servers.items()):
                    if time.monotonic() - used > CHAT_MODEL_IDLE_SECONDS:
                        self._servers.pop(model)
                        server.close()

    def close(self, model: Path | None = None) -> None:
        with self._lock:
            for path in [model] if model else list(self._servers):
                if path in self._servers:
                    self._servers.pop(path)[0].close()


POOL = ModelPool()


def message_chars(project: Project) -> int:
    """The longest message to try: at least as long as the longest one of the use case."""
    return max(MAX_CHAT_CHARS, project.question_chars)


def ask(context: Context, *, variant: str, question: str) -> dict:
    if variant not in measure.VARIANTS:
        raise StudioError(f"{variant!r} is not a set-up of the model")
    if not question.strip() or len(question) > (most := message_chars(context.project)):
        raise Refused(f"A message has 1 to {most:,} characters")
    if variant != measure.TRAINED and variant not in measure.baselines(
        context.project, context.config["model"]
    ):
        raise Refused("This model never reasons, so it has no version with thinking")
    exported = context.outputs("export")
    if not exported or not Path(exported["path"]).is_file():
        raise Refused("The trained model is not on this Mac")
    started = time.monotonic()
    if context.trainer.name == "fake":
        skill = SKILLS.get(variant, context.outputs("train").get("skill", 0.0))
        project, rng = context.project, random.Random(f"{context.id}{context.loop}{variant}{question}")
        right = project.starters[0]["answer"] if project.starters else ""
        text = attempt(rng, project.form.name, question, right, skill)
        finished = True
    else:
        text, finished = _really_ask(context, variant, question, Path(exported["path"]))
    problems = context.project.problems(question, text) if finished else ["Cut by the length limit"]
    return {"answer": text, "problems": problems, "seconds": round(time.monotonic() - started, 2)}


def _really_ask(context: Context, variant: str, question: str, trained: Path) -> tuple[str, bool]:
    model = catalogue.model(context.config["model"])
    used = measure.set_up(context.project, variant, model.id)
    path = trained if used["trained"] else context.paths.base_gguf(model.id, model.revision)
    if not path.is_file():
        raise Refused("The original model is not on this Mac yet. The next training brings it.")
    server = POOL.get(path, context.folder / "chat.txt", llama.mark_of(context.paths.home))
    reply = server.ask(used, {"prompt": question, "history": []}, context.project.answer)
    return reply["answer"], reply["finished"]
