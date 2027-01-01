"""Answers, judges and times every variant with llama.cpp: `python -m studio.trainer.score_job <folder>`."""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from studio_gpu.report import FolderReport

from studio.judging import rules as judging
from studio.llama import LETTER, PARALLEL, LlamaServer
from studio.measure import BOTH, TO_THE_END, WHOLE, grade, interval, settle, way_timed
from studio.power import Gate
from studio.projects import load_project
from studio.trainer.answering import run

LETTERS = "ABCD"
ORDERS = 2
NOTHING = "(none)"
TIMING = "First answers of each prompt, to tell the time"
PLACES = re.compile(r"\{(reply|[ABCD])\}")


def meaning_options(row: dict, order: int) -> list[str]:
    """The same shuffles as the judge the baselines were first measured with, so the scores compare."""
    options = [row["meaning"], *row["wrong"]]
    random.Random(row["id"] * 100 + order).shuffle(options)
    return options[2:] + options[:2] if order else options


def meaning_question(template: str, reply: str, options: list[str]) -> str:
    """Fills the use case's own question in one pass, so nothing inside an answer is ever read as a place."""
    held = {"reply": reply or NOTHING, **dict(zip(LETTERS, options, strict=True))}
    return PLACES.sub(lambda place: held[place[1]], template)


def in_parallel(work: Callable, items: list) -> list:
    with ThreadPoolExecutor(PARALLEL) as pool:
        return list(pool.map(work, items))


class Lines:
    """One JSON object per line, on disk as soon as it is known. A line cut by a crash is ignored."""

    def __init__(self, path: Path) -> None:
        self._lock = threading.Lock()
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        self.found = [json.loads(line) for line in text[: text.rfind("\n") + 1].split("\n")[:-1]]
        if text and not text.endswith("\n"):
            path.write_text(text[: text.rfind("\n") + 1], encoding="utf-8")
        self._out = path.open("a", encoding="utf-8")

    def add(self, line: dict) -> None:
        with self._lock:
            self.found.append(line)
            self._out.write(json.dumps(line, ensure_ascii=False, allow_nan=False) + "\n")
            self._out.flush()

    def close(self) -> None:
        self._out.close()


def judgement_key(spec: dict, question: dict, asked: str) -> str:
    """The same judge, program and settings, message, emoji, choices and order. Anything else is new."""
    parts = [Path(spec["judge"]).name, Path(spec["server"]).parent.name, LETTER, question, asked]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def judge(
    server: LlamaServer, spec: dict, task: dict, replies: list[str], known: Lines, gate: Gate
) -> tuple[list[list[str]], int]:
    """The meanings read in each reply, and how many were known already. The judge never sees the message."""
    jobs = []
    for row, question, reply in zip(task["rows"], task["questions"], replies, strict=True):
        for order in range(ORDERS):
            options = meaning_options(row, order)
            asked = meaning_question(spec["judge_question"], reply, options)
            jobs.append((judgement_key(spec, question, asked), asked, options))
    chosen = {line["key"]: line["choice"] for line in known.found}
    left = list({job[0]: job for job in jobs if job[0] not in chosen}.values())

    def read(job: tuple) -> None:
        key, asked, options = job
        gate.wait()
        choice = options[LETTERS.index(server.choose(asked, LETTERS))]
        chosen[key] = choice
        known.add({"key": key, "choice": choice})

    in_parallel(read, left)
    found = [chosen[key] for key, _, _ in jobs]
    return [found[start : start + ORDERS] for start in range(0, len(found), ORDERS)], len(jobs) - len(left)


def follow(
    server: LlamaServer, spec: dict, task: dict, replies: list[str], known: Lines, gate: Gate
) -> tuple[list[list[int]], int]:
    """The rules that each reply breaks, by their numbers. One worker reads all the rules of a reply, so that
    the judge keeps the conversation in memory from one rule to the next."""
    found = {line["key"]: line["choice"] for line in known.found}
    letters, reused = judging.FOLLOWS + judging.BREAKS, 0
    jobs = [
        [judging.question(rule, question, row["reference"], reply) for rule in task["rules"]]
        for row, question, reply in zip(task["rows"], task["questions"], replies, strict=True)
    ]
    keys = [[judgement_key(spec, {}, asked) for asked in job] for job in jobs]
    reused = sum(key in found for own in keys for key in own)

    def read(place: int) -> None:
        for key, asked in zip(keys[place], jobs[place], strict=True):
            if key not in found:
                gate.wait()
                found[key] = server.choose(asked, letters)
                known.add({"key": key, "choice": found[key]})

    in_parallel(read, list(range(len(jobs))))
    broken = [[n for n, key in enumerate(own, 1) if found[key] == judging.BREAKS] for own in keys]
    return broken, reused


def choose(server: LlamaServer, task: dict, lines: Lines, gate: Gate) -> dict:
    """One letter each time a question is asked, after the solved ones. Letters already on disk are kept."""
    shown = tuple((asked, right) for asked, right in task["shown"])
    known = {line["index"]: line["letter"] for line in lines.found}
    started, paused = time.monotonic(), gate.paused_seconds

    def one(index: int) -> None:
        gate.wait()
        letter = server.choose(task["questions"][index]["prompt"], LETTERS, shown)
        known[index] = letter
        lines.add({"index": index, "letter": letter})

    in_parallel(one, [index for index in range(len(task["questions"])) if index not in known])
    seconds = time.monotonic() - started - (gate.paused_seconds - paused)
    answers = [{"answer": known[index], "finished": True} for index in range(len(task["questions"]))]
    return {"answers": answers, "seconds": round(seconds, 2)}


class Parts:
    """Finished parts stay on disk under the name of what they measure, so a stopped job loses one at most."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self._folder / name

    def load(self, name: str) -> dict | None:
        path = self._folder / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def save(self, name: str, part: dict) -> None:
        partial = self._folder / f"{name}.partial"
        partial.write_text(json.dumps(part, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        partial.replace(self._folder / f"{name}.json")

    def lines(self, name: str) -> Lines:
        return Lines(self._folder / f"{name}.jsonl")


def _ask(
    server: LlamaServer, task: dict, sampling: dict, lines: Lines, gate: Gate, *, most: int, timed: str
) -> None:
    """Continues after the answers already on disk, up to the first `most` questions, and never asks for those
    that come with the task. The time counts neither pauses nor time between runs."""
    run = 1 + max((line["run"] for line in lines.found), default=0)
    have = {line["index"] for line in lines.found} | {one["index"] for one in task.get("kept", ())}
    started, paused = time.monotonic(), gate.paused_seconds

    def ask(index: int) -> None:
        gate.wait()
        reply = server.ask(task["variant"], task["questions"][index], sampling)
        seconds = time.monotonic() - started - (gate.paused_seconds - paused)
        lines.add({"index": index, "run": run, "seconds": seconds, "timed": timed, "reply": reply})

    in_parallel(ask, [index for index in range(min(most, len(task["questions"]))) if index not in have])


def _answer(server: LlamaServer, task: dict, sampling: dict, lines: Lines, gate: Gate, *, timed: str) -> dict:
    _ask(server, task, sampling, lines, gate, most=len(task["questions"]), timed=timed)
    ways = {way_timed(line) for line in lines.found} | ({task["kept_timed"]} if task.get("kept") else set())
    replies = {one["index"]: one["reply"] for one in (*task.get("kept", ()), *lines.found)}
    longest: dict[int, float] = {}
    for line in lines.found:
        longest[line["run"]] = max(longest.get(line["run"], 0.0), line["seconds"])
    answers = [replies[index] for index in range(len(task["questions"]))]
    seconds = round(task.get("kept_seconds", 0.0) + sum(longest.values()), 2)
    return {"answers": answers, "seconds": seconds, "timed": ways.pop() if len(ways) == 1 else BOTH}


def score(spec: dict, folder: Path, report: FolderReport, *, max_seconds: int) -> dict:
    """The original and the trained model go through the same conversion, server and sampling."""
    parts, gate, checked = Parts(Path(spec["parts"])), Gate(report.send), {}
    ended = load_project(Path(spec["projects"]), spec["project"]).form.ended
    timed = TO_THE_END if ended else WHOLE

    def serve(model: str) -> LlamaServer:
        gate.wait()
        return LlamaServer(
            spec["server"],
            Path(model),
            life_seconds=max_seconds,
            log=folder / "llama-server.txt",
            ended=ended,
        )

    for task in spec["tasks"]:
        if "given" in task and parts.load(f"{task['part']}-answers") is None:
            parts.save(f"{task['part']}-answers", {"answers": task["given"], "seconds": 0.0})

    for trained, model in ((True, spec["trained_gguf"]), (False, spec["base_gguf"])):
        subject = "trained" if trained else "original"
        own = [task for task in spec["tasks"] if task["variant"]["trained"] == trained]
        left = [task for task in own if parts.load(f"{task['part']}-answers") is None]
        general_part = f"{spec['general']['keys'][subject]}-answers"
        wants_general = subject in spec["general"]["subjects"]
        known = parts.load(general_part) if wants_general else None
        if left or (wants_general and known is None):
            gate.phase(f"Loading the {subject} model")
            server = serve(model)
            try:
                server.warm_up()
                if first := spec.get("timed_first", 0):
                    gate.phase(TIMING)
                    for task in left:
                        lines = parts.lines(f"{task['part']}-answers")
                        _ask(server, task, spec["sampling"], lines, gate, most=first, timed=timed)
                        lines.close()
                for task in left:
                    gate.phase(f"{task['variant']['label']}: {task['label']}")
                    lines = parts.lines(f"{task['part']}-answers")
                    answered = _answer(server, task, spec["sampling"], lines, gate, timed=timed)
                    lines.close()
                    parts.save(f"{task['part']}-answers", answered)
                    report.send(
                        "log", line=f"{len(answered['answers'])} answers in {answered['seconds']:.1f} s"
                    )
                if wants_general and known is None:
                    gate.phase(f"General questions: {subject} model")
                    lines = parts.lines(general_part)
                    known = choose(server, spec["general"]["task"], lines, gate)
                    lines.close()
                    parts.save(general_part, known)
            finally:
                server.close()
        if wants_general:
            assert known is not None, "the general questions have just been answered"
            checked[subject] = known

    _judge_all(spec, parts, report, gate, serve)
    measured = []
    for task in spec["tasks"]:
        answered = parts.load(f"{task['part']}-answers")
        meaning = _meaning(parts, task) if task["rows"] else {"meaning": None, "read": None}
        assert answered is not None and meaning is not None, "every part has just been measured"
        measured.append({"key": task["key"], **answered, **meaning})
    return {"measured": measured, "general": checked}


def _meaning(parts: Parts, task: dict) -> dict | None:
    """None also for a part saved before the judge's choices were kept. Its judgements are all known."""
    part = parts.load(f"{task['read_as']}-meaning")
    return part if part and "read" in part else None


def _judge_all(
    spec: dict, parts: Parts, report: FolderReport, gate: Gate, serve: Callable[[str], LlamaServer]
) -> None:
    """In the order of the tasks, so that the result people wait for comes first."""
    project = load_project(Path(spec["projects"]), spec["project"])
    left = [task for task in spec["tasks"] if task["rows"] and _meaning(parts, task) is None]
    if not left:
        return
    gate.phase(f"Loading the judge: {project.judge.name}")
    server, known = serve(spec["judge"]), parts.lines("judgements")
    try:
        for task in left:
            gate.phase(f"Judging: {task['variant']['label']}, {task['label']}")
            answered = parts.load(f"{task['part']}-answers")
            assert answered is not None, "answers come before their judge"
            replies = [project.shown(answer["answer"]) for answer in answered["answers"]]
            started = time.monotonic()
            if task["rules"]:
                broken, reused = follow(server, spec, task, replies, known, gate)
                shares = [0.0 if rules else 1.0 for rules in broken]
                spent = round(time.monotonic() - started, 2)
                part = {"meaning": shares, "read": broken, "judged_seconds": spent}
                parts.save(f"{task['read_as']}-meaning", part)
                report.send(
                    "log",
                    line=f"{task['variant']['label']}, {task['label']}: {sum(shares):.0f} of {len(shares)} "
                    f"follow the rules. {len(replies)} answers read in {spent:.0f} s, {reused} rules reused",
                )
                continue
            read, reused = judge(server, spec, task, replies, known, gate)
            shares = [
                sum(choice == row["meaning"] for choice in chosen) / ORDERS
                for row, chosen in zip(task["rows"], read, strict=True)
            ]
            parts.save(f"{task['read_as']}-meaning", {"meaning": shares, "read": read})
            judged = settle(
                project,
                [row["reference"] for row in task["rows"]],
                {"answers": answered["answers"], "meaning": shares, "read": read},
            )
            metrics, _ = grade(project, task["questions"], answered["answers"], judged["meaning"])
            low, high = interval(metrics[project.main_metric] * len(replies), len(replies))
            report.send(
                "log",
                line=f"{task['variant']['label']}, {task['label']}: {metrics[project.main_metric]:.1%}, "
                f"range {low:.0%} to {high:.0%}. {len(replies) * ORDERS - reused} judgements in "
                f"{time.monotonic() - started:.0f} s, {reused} reused",
            )
    finally:
        known.close()
        server.close()


if __name__ == "__main__":
    run(score)
