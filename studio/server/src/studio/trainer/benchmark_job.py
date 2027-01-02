"""Asks every question of the chosen benchmarks: `python -m studio.trainer.benchmark_job <folder>`."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from studio_gpu.report import FolderReport

from studio.games import player
from studio.llama import LlamaServer
from studio.measure import WHOLE
from studio.power import Gate
from studio.trainer.answering import run
from studio.trainer.score_job import Lines, Parts, _answer, choose, in_parallel

TELL_SECONDS = 2.0


class Counted(Lines):
    """Lines that also tell the page how many questions are answered."""

    def __init__(self, path: Path, report: FolderReport, total: int) -> None:
        super().__init__(path)
        self._report, self._total, self._told = report, total, 0.0

    def add(self, line: dict) -> None:
        super().add(line)
        if time.monotonic() - self._told > TELL_SECONDS:
            self._told = time.monotonic()
            self._report.send("progress", done=len(self.found), total=self._total, **self._won())

    def _won(self) -> dict:
        """Nothing when these aren't games, or when some were saved before a win was written down."""
        known = all("won" in line for line in self.found)
        return {"won": sum(line["won"] for line in self.found)} if known else {}


def _play(server: LlamaServer, task: dict, lines: Lines, gate: Gate) -> dict:
    """Whole games, a few at a time. Each turn is one call, asked after everything said before it."""
    known = {line["index"]: line["calls"] for line in lines.found}
    run, started, paused = uuid.uuid4().hex, time.monotonic(), gate.paused_seconds

    def play(index: int) -> None:
        game = task["questions"][index]

        def answer(history: list[dict], message: str) -> str:
            gate.wait()
            return server.ask(task["variant"], {"prompt": message, "history": history}, task["sampling"])[
                "answer"
            ]

        known[index] = player.play(answer, game["book"], game["task"])
        won = player.outcome(game["book"], game["task"], known[index]).won
        spent = time.monotonic() - started - (gate.paused_seconds - paused)
        lines.add({"index": index, "calls": known[index], "won": won, "run": run, "seconds": round(spent, 2)})

    in_parallel(play, [index for index in range(len(task["questions"])) if index not in known])
    longest: dict[str, float] = {}
    for line in lines.found:
        longest[line.get("run", "")] = max(longest.get(line.get("run", ""), 0.0), line.get("seconds", 0.0))
    answers = [
        {"answer": "\n".join(known[index]), "finished": True} for index in range(len(task["questions"]))
    ]
    return {"answers": answers, "seconds": round(sum(longest.values()), 2)}


WAYS = {"choice": choose, "game": _play}


def measure(spec: dict, folder: Path, report: FolderReport, *, max_seconds: int) -> dict:
    """Each benchmark is sent as soon as it is done, so that a stopped job keeps those before. With
    `read_on_disk` its answers stay in their part, where the studio reads them."""
    parts, gate, done = Parts(Path(spec["parts"])), Gate(report.send), 0
    for subject in spec["subjects"]:
        gate.phase(f"Loading {subject['label']}")
        gate.wait()
        log = folder / "llama-server.txt"
        server = LlamaServer(spec["server"], Path(subject["gguf"]), life_seconds=max_seconds, log=log)
        try:
            server.warm_up()
            for task in spec["tasks"]:
                key = subject["keys"].get(task["id"])
                if key is None:
                    continue
                gate.phase(f"{task['name']}: {subject['label']}")
                part = parts.load(f"{key}-answers")
                if part is None:
                    path = Path(spec["parts"]) / f"{key}-answers.jsonl"
                    lines = Counted(path, report, len(task["questions"]))
                    part = (
                        WAYS[task["kind"]](server, task, lines, gate)
                        if task["kind"] in WAYS
                        else _answer(server, task, task["sampling"], lines, gate, timed=WHOLE)
                    )
                    lines.close()
                    parts.save(f"{key}-answers", part)
                told = {"seconds": part["seconds"]} if spec.get("read_on_disk") else part
                report.send("measured", benchmark=task["id"], subject=subject["name"], **told)
                done += 1
        finally:
            server.close()
    return {"measured": done}


if __name__ == "__main__":
    run(measure)
