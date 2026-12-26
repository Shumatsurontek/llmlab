from __future__ import annotations

import json
import re
import threading

import pytest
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
        _answer(first, TASK, {}, Lines(tmp_path / "part.jsonl"), Gate())
    answered = _answer(second, TASK, {}, Lines(tmp_path / "part.jsonl"), Gate())
    assert sorted(first.calls + second.calls) == [f"message {index}" for index in range(10)]
    assert [answer["answer"] for answer in answered["answers"]] == [f"MESSAGE {index}" for index in range(10)]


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


def test_the_general_check_shows_the_same_solved_questions_to_every_model():
    seen = []

    class Checked:
        def choose(self, asked: str, letters: str, shown: tuple = ()) -> str:
            seen.append(shown)
            return "A"

    rows = [{"question": f"q{index}", "options": ["a", "b", "c", "d"], "right": "A"} for index in range(3)]
    assert score_job.general(Checked(), rows, rows[:2]) == 3
    assert all(len(shown) == 2 and shown[0][1] == "A" for shown in seen)
