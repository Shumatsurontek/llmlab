from __future__ import annotations

import json
import time

import pytest
from studio.errors import Refused, Stopped
from studio.limits import CLAUDE_MAX_TURNS, CLAUDE_READ_USD, CLAUDE_WRITE_USD
from studio.pipeline.writing import claude_ceiling

from studio import claude_cli, engine

ANSWER = """
open(SEEN + "/call.json", "w").write(json.dumps({
    "argv": sys.argv[1:], "cwd": os.getcwd(), "files": os.listdir("."), "env": dict(os.environ),
    "stdin": sys.stdin.read()}))
print(json.dumps({"type": "assistant", "message": {"id": "m1", "model": "claude-test-1", "content": []}}))
print(json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.02,
                  "structured_output": {"ok": True}}))
"""
SCHEMA = {"type": "object"}


def ask(**changes):
    options = {
        "prompt": "hello",
        "system": "be brief",
        "schema": SCHEMA,
        "model": "claude-sonnet-5-6",
        "config_dir": "",
        "max_usd": 0.12,
        "max_seconds": 5,
        "should_stop": lambda: False,
    } | changes
    return claude_cli.ask(**options)


def test_claude_gets_no_tools_no_files_no_user_settings_and_no_secrets(fake_claude, monkeypatch):
    seen = fake_claude(ANSWER)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-travel")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "must-not-travel")
    reply = ask()
    call = json.loads((seen / "call.json").read_text())
    argv = call["argv"]
    value = {
        flag: argv[argv.index(flag) + 1] for flag in ("--tools", "--setting-sources", "--max-budget-usd")
    }
    assert value == {"--tools": "", "--setting-sources": "", "--max-budget-usd": "0.12"}
    assert {
        "--safe-mode",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--no-session-persistence",
    } <= set(argv)
    assert call["files"] == [] and "studio-claude-" in call["cwd"]
    assert "must-not-travel" not in json.dumps(call)
    assert call["stdin"] == "hello" and "hello" not in argv
    assert (reply.data, reply.cost_usd, reply.model) == ({"ok": True}, 0.02, "claude-test-1")


def test_the_chosen_configuration_folder_reaches_claude(fake_claude, tmp_path):
    seen = fake_claude(ANSWER)
    ask(config_dir=str(tmp_path))
    assert json.loads((seen / "call.json").read_text())["env"]["CLAUDE_CONFIG_DIR"] == str(tmp_path)


def test_a_slow_call_is_killed_and_charged_at_its_ceiling(fake_claude):
    fake_claude("time.sleep(30)")
    started = time.monotonic()
    with pytest.raises(claude_cli.ClaudeFailed, match="more than 0 seconds") as failure:
        ask(max_seconds=0)
    assert failure.value.cost_usd == 0.12
    assert time.monotonic() - started < 5


def test_stop_interrupts_a_call(fake_claude):
    fake_claude("time.sleep(30)")
    with pytest.raises(Stopped):
        ask(should_stop=lambda: True)


def test_the_number_of_turns_is_bounded(fake_claude):
    fake_claude(f"""
for turn in range({CLAUDE_MAX_TURNS + 1}):
    print(json.dumps({{"type": "assistant", "message": {{"id": str(turn), "content": []}}}}), flush=True)
time.sleep(30)
""")
    with pytest.raises(claude_cli.ClaudeFailed, match="turns"):
        ask()


def test_an_error_from_claude_keeps_its_cost(fake_claude):
    fake_claude(
        """print(json.dumps({"type": "result", "is_error": True, "total_cost_usd": 0.03,
                             "result": "no credit"}))"""
    )
    with pytest.raises(claude_cli.ClaudeFailed, match="no credit") as failure:
        ask()
    assert failure.value.cost_usd == 0.03


def test_the_ceiling_counts_every_call_of_every_loop():
    options = {
        "writer": "claude",
        "writer_model": "claude-sonnet-5-6",
        "pilot_model": "claude-sonnet-5-6",
        "waiting": 0,
    }
    one = claude_ceiling(new_examples=1000, max_loops=1, **options)
    assert one == pytest.approx(
        20 * CLAUDE_WRITE_USD["claude-sonnet-5-6"] + (6 + 6 + 1) * CLAUDE_READ_USD["claude-sonnet-5-6"]
    )
    assert one <= 4, "a first batch of 1,000 examples must stay under four dollars"
    assert claude_ceiling(new_examples=1000, max_loops=3, **options) > one
    assert claude_ceiling(new_examples=1000, max_loops=1, **options | {"waiting": 400}) > one


WRITES_THEN_FAILS = """
count = len(os.listdir(SEEN))
open(f"{SEEN}/{count}", "w").close()
if count == 1:
    print(json.dumps({"type": "result", "is_error": True, "total_cost_usd": 0.01, "result": "overloaded"}))
else:
    rows = [{"question": f"Message {count} about {word}", "answer": "🐱", "meaning": f"{word} {count}",
             "language": "English", "topic": "greetings and small talk"} for word in ("cats", "trains")]
    print(json.dumps({"type": "result", "is_error": False, "total_cost_usd": 0.02,
                      "structured_output": {"examples": rows}}))
"""


def test_a_failed_batch_continues_without_paying_for_finished_calls(studio, fake_claude):
    seen = fake_claude(WRITES_THEN_FAILS)
    options = {"writer": "claude", "writer_model": "claude-sonnet-5-6", "pilot_model": "claude-sonnet-5-6"}
    ceiling = claude_ceiling(new_examples=150, max_loops=1, waiting=0, **options)
    pipeline_id = studio.create(writer="claude", examples=150, ceiling=ceiling)
    assert studio.advance(pipeline_id) == "failed"
    assert "overloaded" in studio.pipeline(pipeline_id)["reason"]
    engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
    studio.advance(pipeline_id)
    assert studio.step(pipeline_id, "write")["outputs"] | {"batch": ""} == {
        "received": 6,
        "calls": 3,
        "model": "claude-sonnet-5-6",
        "batch": "",
    }
    assert len(list(seen.iterdir())) >= 4
    writing = [entry["spent_usd"] for entry in studio.ledger("claude") if entry["step"] == "write"]
    assert writing == [0.02, 0.01, 0.02, 0.02]


def test_a_simulation_never_calls_the_real_claude(studio, monkeypatch):
    monkeypatch.delenv("STUDIO_CLAUDE", raising=False)
    with pytest.raises(Refused, match="never calls Claude"):
        studio.create(writer="claude")


def test_a_simulated_run_started_with_claude_cannot_be_resumed_with_it(studio, fake_claude, monkeypatch):
    fake_claude("")
    options = {"writer_model": "claude-sonnet-5-6", "pilot_model": "claude-sonnet-5-6"}
    ceiling = claude_ceiling(new_examples=75, max_loops=1, writer="claude", waiting=0, **options)
    pipeline_id = studio.create(writer="claude", ceiling=ceiling)
    engine.stop(studio.connection, studio.trainer, pipeline_id)
    assert studio.advance(pipeline_id) == "stopped"
    monkeypatch.delenv("STUDIO_CLAUDE")
    with pytest.raises(Refused, match="never calls Claude"):
        engine.resume(studio.connection, studio.paths, studio.trainer, pipeline_id)
