from __future__ import annotations

import json

import pytest
from studio.settings import STARTING_SETTINGS

from studio import claude_cli, examples

BODY = {
    "project": "emoji",
    "model": "LiquidAI/LFM3-1.7B",
    "writer": "stand-in",
    "new_examples": 75,
    "max_loops": 1,
    "writer_model": "claude-sonnet-5-6",
    "pilot_model": "claude-sonnet-5-6",
    "claude_ceiling_usd": 0.0,
    "settings": {**STARTING_SETTINGS.model_dump(), "gpu": "L4", "batch_size": 16},
    "score_tests": True,
    "keep_weights": False,
    "benchmarks": [],
    "focus": "",
}


@pytest.mark.parametrize(
    "headers",
    [{"origin": "https://evil.example"}, {"origin": ""}, {"host": "evil.example"}, {"origin": "null"}],
)
def test_another_website_cannot_start_or_stop_anything(client, headers):
    assert client.post("/api/pipelines", json=BODY, headers=headers).status_code == 403


def test_a_form_post_is_refused(client):
    assert (
        client.post("/api/pipelines", content="x", headers={"content-type": "text/plain"}).status_code == 403
    )


def test_another_host_name_cannot_read(client):
    assert client.get("/api/studio", headers={"host": "evil.example"}).status_code == 403


def test_the_page_and_the_command_share_one_list_of_steps(client):
    names = [step["name"] for step in client.get("/api/studio").json()["steps"]]
    assert names == ["write", "check", "approve", "price", "train", "export", "score", "compare", "propose"]


def test_a_reload_gets_the_whole_run_back(client, studio):
    pipeline_id = client.post("/api/pipelines", json=BODY).json()["id"]
    studio.advance(pipeline_id)
    assert client.post(f"/api/pipelines/{pipeline_id}/approve", json={"by": "person"}).status_code == 200
    studio.advance(pipeline_id)
    plan = client.get(f"/api/pipelines/{pipeline_id}").json()["steps"][3]["outputs"]
    decision = {"settings": plan["settings"], "approved_usd": plan["worst_usd"]}
    assert client.post(f"/api/pipelines/{pipeline_id}/price", json=decision).status_code == 200
    studio.advance(pipeline_id)
    events = client.get(f"/api/pipelines/{pipeline_id}/events").json()["events"]
    middle = events[len(events) // 2]["seq"]
    rest = client.get(f"/api/pipelines/{pipeline_id}/events", params={"after": middle}).json()["events"]
    assert rest == [event for event in events if event["seq"] > middle]
    question = {"loop": 1, "variant": "trained", "question": "Do you like pizza?"}
    answer = client.post(f"/api/pipelines/{pipeline_id}/chat", json=question).json()
    assert set(answer) == {"answer", "problems", "seconds"}
    refused = client.post(f"/api/pipelines/{pipeline_id}/chat", json={**question, "question": "x" * 501})
    assert "A message has 1 to 500 characters" in refused.text, "the page and the server share one limit"


def test_the_page_can_ask_the_price_again_with_other_settings(client, studio):
    pipeline_id = client.post("/api/pipelines", json=BODY).json()["id"]
    studio.advance(pipeline_id)
    client.post(f"/api/pipelines/{pipeline_id}/approve", json={"by": "person"})
    studio.advance(pipeline_id)
    plan = client.get(f"/api/pipelines/{pipeline_id}").json()["steps"][3]["outputs"]
    address = f"/api/pipelines/{pipeline_id}/price"
    changed = {**plan["settings"], "lora_rank": 32, "batch_size": 4, "method": "dora"}
    answer = client.get(address, params=changed)
    assert answer.status_code == 200, answer.text
    assert answer.json()["settings"] == changed
    assert client.get(address, params={**changed, "lora_rank": 5}).status_code == 422


def test_the_stream_continues_after_the_last_event_the_page_saw(client, studio, monkeypatch):
    monkeypatch.setattr("studio.limits.STREAM_MAX_SECONDS", 0.2)
    pipeline_id = client.post("/api/pipelines", json=BODY).json()["id"]
    studio.advance(pipeline_id)
    events = client.get(f"/api/pipelines/{pipeline_id}/events").json()["events"]
    text = client.get(
        f"/api/pipelines/{pipeline_id}/stream", headers={"last-event-id": str(events[2]["seq"])}
    ).text
    seen = [json.loads(line[6:])["seq"] for line in text.splitlines() if line.startswith('data: {"seq')]
    assert seen == [event["seq"] for event in events[3:]]


def test_a_refusal_reaches_the_page_as_a_sentence(client):
    response = client.post("/api/pipelines", json=BODY | {"claude_ceiling_usd": 9.0})
    assert response.status_code == 409
    assert "ceiling is now $0.00" in response.json()["error"]


def test_the_account_is_shown_and_never_stored(client, paths, monkeypatch):
    status = {"signed_in": True, "email": "someone@example.com", "plan": "max", "error": ""}
    monkeypatch.setattr(claude_cli, "account", lambda _: status)
    assert client.get("/api/claude").json()["email"] == "someone@example.com"
    stored = b"".join(path.read_bytes() for path in paths.home.rglob("*") if path.is_file())
    assert b"someone@example.com" not in stored


@pytest.mark.parametrize("project", ["emoji", "tool-call"])
def test_every_page_of_every_use_case_has_its_data(client, project):
    known = next(entry for entry in client.get("/api/studio").json()["projects"] if entry["id"] == project)
    for address in (
        "data",
        "benchmark",
        "models",
        "talk",
        "examples?writer=stand-in",
        f"versions?on={known['main_test']}",
    ):
        answered = client.get(f"/api/projects/{project}/{address}")
        assert answered.status_code == 200, f"{address}: {answered.text}"


def test_every_page_counts_the_examples_without_reading_them(client, connection, monkeypatch):
    """Reading them all, twenty times at once, kept the home page empty for more than 15 seconds."""
    rows = [
        {"question": f"message {n}", "answer": "🙂", "language": "English", "topic": "a"} for n in range(9)
    ]
    examples.add(connection, "emoji", batch_id="b", source="template", rows=rows[:6])
    examples.add(connection, "emoji", batch_id="c", source=examples.STAND_IN, rows=rows[6:])
    connection.execute("UPDATE examples SET status = 'approved' WHERE id % 2 = 0")
    held = {
        (writer, status): len(examples.pool(connection, "emoji", writer=writer, status=status))
        for writer in ("claude", examples.STAND_IN)
        for status in ("pending", "approved")
    }

    def read_all(*_, **__):
        raise AssertionError("a page read every example")

    monkeypatch.setattr(examples, "pool", read_all)
    emoji = next(one for one in client.get("/api/studio").json()["projects"] if one["id"] == "emoji")
    told = {(writer, "pending"): count for writer, count in emoji["waiting"].items()}
    assert told | {(writer, "approved"): count for writer, count in emoji["approved"].items()} == held
    assert sum(held.values()) == 6 + 9


def test_a_page_opened_before_the_automatic_card_still_works(client, studio):
    """Its requests don't name `auto_card`. They mean what they meant then: the card that they name."""
    older = {name: value for name, value in BODY["settings"].items() if name != "auto_card"}
    pipeline_id = client.post("/api/pipelines", json={**BODY, "settings": older}).json()["id"]
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    address = f"/api/pipelines/{pipeline_id}/price"
    answer = client.get(address, params=older)
    assert answer.status_code == 200, answer.text
    plan = answer.json()
    assert (plan["settings"]["gpu"], plan["settings"]["auto_card"]) == ("L4", False)
    decision = {"settings": older, "approved_usd": plan["worst_usd"]}
    assert client.post(address, json=decision).status_code == 200


def test_the_other_settings_stay_required_from_any_page(client):
    broken = {name: value for name, value in BODY["settings"].items() if name != "most_minutes"}
    assert client.post("/api/pipelines", json={**BODY, "settings": broken}).status_code == 422


def test_a_message_as_long_as_those_of_the_use_case_can_be_tried(client):
    longest = {one["id"]: one["message_chars"] for one in client.get("/api/studio").json()["projects"]}
    assert longest["emoji"] == 500, "a use case of short messages keeps the usual room"
    assert longest["sql"] == 2500, "a question of SQL carries its tables, and most pass 500 characters"
