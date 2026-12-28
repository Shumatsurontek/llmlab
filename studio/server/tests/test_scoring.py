from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import pytest
from conftest import PROJECTS
from studio.benchmarks import offered
from studio.measure import BOTH, TO_THE_END, WHOLE, same_clock
from studio.trainer import score_job
from studio.trainer.score_job import Lines, _answer, judge, judgement_key


class Gate:
    paused_seconds = 0.0

    def wait(self) -> None: ...


class Server:
    """Answers and judges at once, and dies after `lasts` calls like a job that is stopped."""

    def __init__(self, lasts: int = 1000) -> None:
        self.lasts, self.calls, self._lock = lasts, [], threading.Lock()

    def _call(self, what: str) -> None:
        with self._lock:
            if len(self.calls) >= self.lasts:
                raise ConnectionError("stopped")
            self.calls.append(what)

    def ask(self, variant, question, sampling) -> dict:
        self._call(question["prompt"])
        return {"answer": question["prompt"].upper(), "finished": True}

    def choose(self, asked: str, letters: str) -> str:
        self._call(asked)
        return re.search(r"([ABCD])\. right", asked)[1]


SPEC = {
    "judge_question": "{reply}\nA. {A}\nB. {B}\nC. {C}\nD. {D}",
    "judge": "/models/judge.gguf",
    "server": "/llama-2.86.1/llama-server",
}
TASK = {
    "variant": {},
    "questions": [{"prompt": f"message {index}", "history": []} for index in range(10)],
    "rows": [{"id": index, "meaning": "right", "wrong": ["x", "y", "z"]} for index in range(10)],
}


@pytest.fixture(autouse=True)
def one_at_a_time(monkeypatch):
    monkeypatch.setattr(score_job, "PARALLEL", 1)


def test_a_stop_loses_no_answer_and_none_is_asked_twice(tmp_path):
    first, second = Server(lasts=6), Server()
    with pytest.raises(ConnectionError):
        _answer(first, TASK, {}, Lines(tmp_path / "part.jsonl"), Gate(), timed=WHOLE)
    answered = _answer(second, TASK, {}, Lines(tmp_path / "part.jsonl"), Gate(), timed=WHOLE)
    assert sorted(first.calls + second.calls) == [f"message {index}" for index in range(10)]
    assert [answer["answer"] for answer in answered["answers"]] == [f"MESSAGE {index}" for index in range(10)]


@pytest.mark.parametrize(
    ("before", "after", "said"),
    [(TO_THE_END, TO_THE_END, TO_THE_END), (None, TO_THE_END, BOTH), (None, WHOLE, WHOLE)],
)
def test_a_measure_says_how_it_was_timed_even_when_it_was_resumed_the_other_way(
    tmp_path, before, after, said
):
    line = {"index": 0, "run": 1, "seconds": 1.0, "reply": {"answer": "A", "finished": True}}
    path = tmp_path / "part.jsonl"
    path.write_text(json.dumps(line | ({"timed": before} if before else {})) + "\n", encoding="utf-8")
    answered = _answer(Server(), TASK, {}, Lines(path), Gate(), timed=after)
    assert answered["timed"] == said
    assert same_clock(answered, answered) is (said != BOTH), "a mixed time can't be set beside any other"


def test_a_line_cut_by_a_crash_is_asked_again(tmp_path):
    path = tmp_path / "lines.jsonl"
    path.write_text(json.dumps({"key": "a"}) + "\n" + '{"key": "b', encoding="utf-8")
    lines = Lines(path)
    lines.add({"key": "c"})
    lines.close()
    assert [line["key"] for line in Lines(path).found] == ["a", "c"]


def test_a_stopped_judge_continues_and_counts_what_it_reused(tmp_path):
    replies = ["👋"] * 10
    first = Server(lasts=7)
    with pytest.raises(ConnectionError):
        judge(first, SPEC, TASK, replies, Lines(tmp_path / "known.jsonl"), Gate())
    second = Server()
    read, reused = judge(second, SPEC, TASK, replies, Lines(tmp_path / "known.jsonl"), Gate())
    assert read == [["right", "right"]] * 10
    assert (reused, len(second.calls)) == (7, 13)


@pytest.mark.parametrize(
    ("spec", "question", "asked"),
    [
        ({**SPEC, "judge": "/models/other.gguf"}, TASK["questions"][0], "A. x"),
        ({**SPEC, "server": "/llama-2.87.0/llama-server"}, TASK["questions"][0], "A. x"),
        (SPEC, TASK["questions"][1], "A. x"),
        (SPEC, {**TASK["questions"][0], "history": [{"role": "user", "content": "hi"}]}, "A. x"),
        (SPEC, TASK["questions"][0], "A. y"),
    ],
)
def test_a_judgement_is_reused_only_when_everything_is_the_same(spec, question, asked):
    assert judgement_key(spec, question, asked) != judgement_key(SPEC, TASK["questions"][0], "A. x")


def test_the_general_check_shows_the_same_solved_questions_to_every_model(tmp_path):
    seen = []

    class Checked:
        def choose(self, asked: str, letters: str, shown: tuple = ()) -> str:
            seen.append(shown)
            return "A"

    task = offered.task(Path(__file__).parents[2] / "projects", offered.GENERAL)
    task["questions"] = task["questions"][:12]
    told = score_job.choose(Checked(), task, Lines(tmp_path / "letters.jsonl"), Gate())
    assert [answer["answer"] for answer in told["answers"]] == ["A"] * 12
    assert all(shown == seen[0] and len(shown) == 8 for shown in seen)


def test_a_letter_already_on_disk_is_never_asked_again(tmp_path):
    asked = []

    class Letters:
        def choose(self, question: str, letters: str, shown: tuple = ()) -> str:
            if len(asked) == 5:
                raise ConnectionError("stopped")
            asked.append(question)
            return "B"

    task = {"shown": [], "questions": [{"prompt": f"q{index}"} for index in range(8)]}
    with pytest.raises(ConnectionError):
        score_job.choose(Letters(), task, Lines(tmp_path / "letters.jsonl"), Gate())
    first, asked[:] = list(asked), []
    score_job.choose(Letters(), task, Lines(tmp_path / "letters.jsonl"), Gate())
    assert sorted(first + asked) == [f"q{index}" for index in range(8)]


class Report:
    def __init__(self) -> None:
        self.phases: list[str] = []

    def send(self, kind: str, **told) -> None:
        if kind == "phase":
            self.phases.append(told["name"])


class Loaded(Server):
    def warm_up(self) -> None: ...

    def close(self) -> None: ...


@pytest.mark.parametrize("first", [0, 12])
def test_the_first_messages_go_to_every_prompt_so_that_the_time_is_soon_known(tmp_path, monkeypatch, first):
    loaded = Loaded()
    monkeypatch.setattr(score_job, "LlamaServer", lambda *_, **__: loaded)
    monkeypatch.setattr(score_job, "_judge_all", lambda *_: None)
    names = ("plain", "thinking")
    tasks = [
        {
            **{"key": name, "part": name, "label": "30 messages", "rows": []},
            "variant": {"trained": False, "label": name},
            "questions": [{"prompt": f"{name} {at}"} for at in range(30)],
        }
        for name in names
    ]
    spec = {
        **{
            "parts": str(tmp_path / "parts"),
            "projects": str(PROJECTS),
            "project": "emoji",
            "server": "",
            "trained_gguf": "",
            "base_gguf": "",
            "sampling": {},
        },
        **{"tasks": tasks, "general": {"keys": {"original": "", "trained": ""}, "subjects": []}},
        "timed_first": first,
    }
    report = Report()
    found = score_job.score(spec, tmp_path, report, max_seconds=60)["measured"]
    begun = {call.split()[0] for call in loaded.calls[:24]}
    assert begun == (set(names) if first else {"plain"})
    assert len(loaded.calls) == len(set(loaded.calls)) == 60, "no message is asked twice"
    assert [one["answers"][29]["answer"] for one in found] == ["PLAIN 29", "THINKING 29"]
    assert (score_job.TIMING in report.phases) == bool(first)
