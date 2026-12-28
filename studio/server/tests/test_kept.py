from __future__ import annotations

import threading
import time
from dataclasses import replace

import pytest
from studio.benchmarks.kept import MOST_KEPT, Kept

from studio import library

ADDRESS = "/api/projects/emoji/benchmark"
TOGETHER = 8


@pytest.fixture
def made(monkeypatch):
    """How many times the benchmark was worked out for a page."""
    real, times = library.benchmark, []

    def counted(*given):
        times.append(time.monotonic())
        return real(*given)

    monkeypatch.setattr("studio.benchmarks.kept.library.benchmark", counted)
    return times


@pytest.fixture
def scored(studio) -> str:
    pipeline_id = studio.to_training()
    studio.advance(pipeline_id)
    return pipeline_id


def version(told: dict) -> dict:
    return next(line for line in told["lines"] if line["kind"] == "trained")


def set_scores(studio, score: float) -> None:
    studio.connection.execute(
        "UPDATE measurements SET metrics = json_set(metrics, ?, ?) WHERE variant = 'trained'",
        (f"$.{studio.project.main_metric}", score),
    )


def test_the_benchmark_is_worked_out_once_while_nothing_changes(client, scored, made):
    first = client.get(ADDRESS)
    assert first.headers["content-type"] == "application/json"
    assert first.json() == client.get(ADDRESS).json() and len(made) == 1


def test_a_version_and_its_first_score_are_seen_at_once(client, studio):
    pipeline_id = studio.to_training()
    assert not any(line["kind"] == "trained" for line in client.get(ADDRESS).json()["lines"])
    studio.advance(pipeline_id)
    line = version(client.get(ADDRESS).json())
    assert line["state"] == "scored" and line["tests"].keys() == {"first", "second"}


@pytest.mark.parametrize("score", [0.25, 0.75])
def test_a_score_that_changes_in_place_is_seen_at_once(client, studio, scored, score):
    client.get(ADDRESS)
    set_scores(studio, score)
    tests = version(client.get(ADDRESS).json())["tests"].values()
    assert {test["metrics"][studio.project.main_metric] for test in tests} == {score}


def test_a_score_saved_during_the_work_is_not_lost(client, studio, scored, monkeypatch):
    real = library.benchmark

    def then_a_score_comes(*given):
        told = real(*given)
        monkeypatch.setattr("studio.benchmarks.kept.library.benchmark", real)
        set_scores(studio, 0.25)
        return told

    monkeypatch.setattr("studio.benchmarks.kept.library.benchmark", then_a_score_comes)
    metric = studio.project.main_metric
    assert version(client.get(ADDRESS).json())["tests"]["first"]["metrics"][metric] != 0.25
    assert version(client.get(ADDRESS).json())["tests"]["first"]["metrics"][metric] == 0.25


def test_a_model_file_that_changes_or_goes_is_seen_though_the_database_says_nothing(
    client, studio, scored, made
):
    file = studio.paths.run_dir(scored, 1) / "model.gguf"
    client.get(ADDRESS)
    file.write_bytes(file.read_bytes() + b"a longer prompt")
    assert version(client.get(ADDRESS).json())["bytes"] == file.stat().st_size
    assert client.request("DELETE", f"/api/pipelines/{scored}/loops/1/model", json={}).status_code == 200
    client.get(ADDRESS)
    assert len(made) == 3


def test_an_original_model_that_arrives_is_seen(client, studio, scored, made):
    client.get(ADDRESS)
    (studio.paths.home / "models").mkdir(exist_ok=True)
    (studio.paths.home / "models" / "new.gguf").write_bytes(b"new")
    client.get(ADDRESS)
    assert len(made) == 2


def test_other_rules_give_another_benchmark(studio, scored, made):
    kept = Kept(studio.paths, studio.trainer)
    assert b"Another rule" not in kept.benchmark(studio.connection, studio.project)
    assert b"Another rule" in kept.benchmark(
        studio.connection, replace(studio.project, score_rule="Another rule")
    )
    kept.close()


def test_no_more_than_a_few_use_cases_are_kept_and_the_oldest_read_goes_first(studio, made):
    kept = Kept(studio.paths, studio.trainer)
    names = [f"case-{number}" for number in range(MOST_KEPT)]
    for name in [*names, names[0], "one-more"]:
        kept.benchmark(studio.connection, replace(studio.project, id=name))
    assert list(kept.held) == [*names[2:], names[0], "one-more"]
    kept.close()


def test_pages_that_ask_together_share_the_work_even_while_a_run_writes(studio, scored, monkeypatch):
    kept, real, times = Kept(studio.paths, studio.trainer), library.benchmark, []
    asked = threading.Barrier(TOGETHER)

    def slow_and_the_run_writes(connection, *given):
        times.append(1)
        time.sleep(0.2)
        connection.execute("UPDATE pipelines SET updated_at = ?", (str(len(times)),))
        return real(connection, *given)

    monkeypatch.setattr("studio.benchmarks.kept.library.benchmark", slow_and_the_run_writes)
    told = []

    def page():
        asked.wait()
        told.append(kept.benchmark(studio.connection, studio.project))

    pages = [threading.Thread(target=page) for _ in range(TOGETHER)]
    for one in pages:
        one.start()
    for one in pages:
        one.join(timeout=20)
    kept.close()
    assert len(told) == TOGETHER and len(times) <= 2
