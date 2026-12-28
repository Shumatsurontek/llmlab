from __future__ import annotations

import contextlib
import http.server
import json
import threading
import time

import pytest
from studio.db import dumps, transaction
from studio.llama import LlamaServer
from studio.rescore import bring_up_to_date

from studio import catalogue, library, measure
from studio.projects import load_project

LFM3, LFM2, QWEN = "LiquidAI/LFM3-1.7B", "LiquidAI/LFM2.5-1.2B-Instruct", "Qwen/Qwen3-1.7B"


class Written(LlamaServer):
    """Keeps what llama.cpp would receive."""

    def __init__(self) -> None:
        self.received = []

    def _prompt(self, messages, *, thinking):
        return "asked " if thinking else "plain "

    def _post(self, path, body):
        self.received.append(body)
        return {"content": "<think>a thought" if "stop" in body else "🙂", "stop_type": "eos"}


@pytest.fixture
def project(paths):
    return load_project(paths.projects, "emoji")


@pytest.mark.parametrize(("model", "gap"), [(LFM3, ""), (QWEN, "\n\n")])
def test_a_forced_format_starts_where_the_model_starts_its_own_answer(project, model, gap):
    server = Written()
    server.ask(measure.set_up(project, "thinking", model), {"prompt": "Hello", "history": []}, project.answer)
    thought, answer = server.received
    assert "grammar" not in thought and answer["grammar"]
    assert answer["prompt"] == f"asked <think>a thought</think>{gap}"


PIECES = ("SELECT name FROM singer", " WHERE name = 'Who?'", "? Wait", ", need to check", " the tables.")
QUERY = "SELECT name FROM singer WHERE name = 'Who?'"


class Slow(http.server.BaseHTTPRequestHandler):
    """Writes one piece at a time, for as long as someone listens, like llama.cpp."""

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200)
        self.end_headers()
        self.server.sent = []
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            for at, piece in enumerate(self.server.pieces, 1):
                stops = at == len(self.server.pieces)
                told = {"content": piece, "stop": stops, "stop_type": self.server.stopped_by if stops else ""}
                self.wfile.write(f"data: {json.dumps(told)}\n\n".encode())
                self.wfile.flush()
                self.server.sent.append(piece)
                time.sleep(0.1)

    def log_message(self, *_):
        pass


@pytest.fixture
def slow():
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow) as served:
        threading.Thread(target=served.serve_forever, daemon=True).start()
        served.stopped_by = "eos"
        yield served
        served.shutdown()


@pytest.mark.parametrize(
    ("pieces", "stopped_by", "answer", "finished"),
    [
        (PIECES, "eos", f"{QUERY}? Wait", True),
        (PIECES[:2], "eos", QUERY, True),
        (PIECES[:2], "limit", QUERY, False),
        (("I count them? Yes. ", *PIECES[:2]), "eos", f"I count them? Yes. {QUERY}", True),
    ],
)
def test_a_query_that_ended_is_not_waited_for(paths, slow, pieces, stopped_by, answer, finished):
    project = load_project(paths.projects, "sql")
    server = Written()
    server._url, server._ended = f"http://127.0.0.1:{slow.server_port}", project.form.ended
    slow.pieces, slow.stopped_by = pieces, stopped_by
    way = measure.set_up(project, "examples", LFM3)
    told = server.ask(way, {"prompt": "Name the singers.", "history": []}, project.answer)
    assert told == {"answer": answer, "finished": finished}
    if pieces == PIECES:
        time.sleep(0.6)
        assert len(slow.sent) < len(PIECES), "the server stops once nobody listens"


def test_a_model_that_never_reasons_has_no_line_with_thinking(project):
    assert "thinking" not in measure.baselines(project, LFM2)
    assert all("thinking" in measure.baselines(project, model) for model in (LFM3, QWEN))


def test_the_scores_of_a_model_that_was_never_cut_keep_their_name(project):
    for test in project.tests:
        for name in measure.BASELINES:
            same = {"test": test, "name": name, "train_job": "", "rule": project.rule_version}
            names = {
                model: [measure.key(project, model=model, **same, cut_after_thinking=cut) for cut in (0, 1)]
                for model in (LFM3, QWEN)
            }
            assert names[LFM3][0] == names[LFM3][1]
            assert (names[QWEN][0] == names[QWEN][1]) == (name != "thinking")


def test_an_old_run_follows_the_prompt_measured_again_and_says_so(studio, project):
    pipeline_id = studio.to_training(model=QWEN)
    studio.advance(pipeline_id)
    studio.as_before_the_choice(pipeline_id)
    connection = studio.connection
    outputs = {name: studio.step(pipeline_id, name, loop=1)["outputs"] for name in ("score", "compare")}
    whole, trained = {}, {}
    with transaction(connection):
        for test in project.tests:
            keys = outputs["score"]["tests"][test.id]
            whole[test.id], trained[test.id] = keys["thinking"], keys["trained"]
            entry = measure.find(connection, keys["thinking"])
            same = {"model": QWEN, "test": test, "name": "thinking", "train_job": "", "rule": entry["rule"]}
            keys["thinking"] = measure.key(project, **same, cut_after_thinking=True)
            wrong = [{**answer, "passed": False, "share": 0.0} for answer in entry["answers"]]
            connection.execute(
                """INSERT INTO measurements SELECT ?, project, model, variant, test, pipeline_id, loop, judge,
                   ?, ?, seconds, created_at, rule, timed FROM measurements WHERE key = ?""",
                (
                    keys["thinking"],
                    dumps({**entry["metrics"], project.main_metric: 0.0}),
                    dumps(wrong),
                    whole[test.id],
                ),
            )
        old = measure.comparison(
            connection, studio.paths.projects, project, [outputs["score"]], chosen={"on": measure.ON_TEST}
        )
        old["general"] = outputs["compare"]["general"]
        for name, value in (("score", outputs["score"]), ("compare", old)):
            connection.execute(
                "UPDATE steps SET outputs = ? WHERE pipeline_id = ? AND name = ? AND loop = 1",
                (dumps(value), pipeline_id, name),
            )
    hidden = [measure.find(connection, key) for key in whole.values()]
    connection.execute(f"DELETE FROM measurements WHERE key IN ({','.join('?' * 2)})", tuple(whole.values()))
    bring_up_to_date(connection, studio.paths.projects)
    assert studio.step(pipeline_id, "compare", loop=1)["outputs"] == old, "nothing moves before the new score"

    for entry in hidden:
        connection.execute(
            f"INSERT INTO measurements VALUES ({', '.join('?' * len(entry))})",
            tuple(dumps(value) if isinstance(value, dict | list) else value for value in entry.values()),
        )
    states = []
    for _ in range(2):
        bring_up_to_date(connection, studio.paths.projects)
        states.append(json.dumps(studio.step(pipeline_id, "compare", loop=1)["outputs"]))
    assert states[0] == states[1], "a second start changes nothing more"
    now = json.loads(states[0])
    for test in now["tests"]:
        keys = {row["name"]: row["key"] for row in test["rows"]}
        assert keys["thinking"] == whole[test["id"]]
        assert keys["trained"] == trained[test["id"]], "the score of the version itself never moves"
    assert now["before"]["tests"] == old["tests"]
    said = library.corrections(connection, studio.paths, studio.project, pipeline_id, 1)
    assert any("measured again: 0% before" in line for line in said)
    assert catalogue.model(QWEN).after_thinking
