"""Asks every question of the chosen benchmarks: `python -m studio.trainer.benchmark_job <folder>`."""

from __future__ import annotations

import time
from pathlib import Path

from studio_gpu.report import FolderReport

from studio.benchmarks.offered import LETTERS
from studio.llama import LlamaServer
from studio.power import Gate
from studio.trainer.answering import run
from studio.trainer.score_job import Lines, Parts, _answer, in_parallel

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
            self._report.send("progress", done=len(self.found), total=self._total)


def _choose(server: LlamaServer, task: dict, lines: Lines, gate: Gate) -> dict:
    """One letter for each question, after the solved ones."""
    shown = tuple((asked, right) for asked, right in task["shown"])
    known = {line["index"]: line["letter"] for line in lines.found}
    started, paused = time.monotonic(), gate.paused_seconds

    def choose(index: int) -> None:
        gate.wait()
        letter = server.choose(task["questions"][index]["prompt"], LETTERS, shown)
        known[index] = letter
        lines.add({"index": index, "letter": letter})

    in_parallel(choose, [index for index in range(len(task["questions"])) if index not in known])
    seconds = time.monotonic() - started - (gate.paused_seconds - paused)
    answers = [{"answer": known[index], "finished": True} for index in range(len(task["questions"]))]
    return {"answers": answers, "seconds": round(seconds, 2)}


def measure(spec: dict, folder: Path, report: FolderReport, *, max_seconds: int) -> dict:
    """Each benchmark is sent as soon as it is done, so that a stopped job keeps those before."""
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
                        _choose(server, task, lines, gate)
                        if task["kind"] == "choice"
                        else _answer(server, task, task["sampling"], lines, gate)
                    )
                    lines.close()
                    parts.save(f"{key}-answers", part)
                report.send("measured", benchmark=task["id"], subject=subject["name"], **part)
                done += 1
        finally:
            server.close()
    return {"measured": done}


if __name__ == "__main__":
    run(measure)
