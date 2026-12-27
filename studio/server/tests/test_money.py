from __future__ import annotations

import pytest
from studio.db import now
from studio.errors import Refused, StudioError
from studio.limits import (
    CLAUDE_LIMIT_USD,
    CLAUDE_READ_USD,
    GPU_BUDGET_USD,
    GUARD_LATE_SECONDS,
    SCALEDOWN_SECONDS,
    STARTUP_MAX_SECONDS,
)
from studio.pipeline.writing import claude_ceiling
from studio.settings import STARTING_SETTINGS

from studio import catalogue, engine, estimate, gpu_job, ledger


def spend(connection, usd: float, account: str = "fake") -> None:
    connection.execute(
        "INSERT INTO ledger VALUES (?, ?, 'old', 1, 'train', 'settled', ?, ?, '', ?, ?)",
        (f"old-{usd}-{account}", account, usd, usd, now(), now()),
    )


def reserve(connection, job_id: str, usd: float, account: str = "fake") -> None:
    ledger.reserve_gpu(
        connection, account=account, job_id=job_id, pipeline_id="p", loop=1, step="train", worst_usd=usd
    )


def test_a_job_that_could_pass_the_limit_is_refused_and_leaves_no_reservation(connection):
    spend(connection, GPU_BUDGET_USD - 0.50)
    with pytest.raises(Refused, match="could pass"):
        reserve(connection, "job", 0.51)
    assert ledger.committed(connection, "fake") == (GPU_BUDGET_USD - 0.50, 0)
    reserve(connection, "job", 0.50)


def test_only_one_gpu_job_at_a_time(connection):
    reserve(connection, "first", 0.1)
    with pytest.raises(Refused, match="One at a time"):
        reserve(connection, "second", 0.1)
    ledger.settle(connection, "first", spent_usd=0.05, note="")
    reserve(connection, "second", 0.1)


def test_a_job_that_may_still_run_keeps_its_whole_reservation_and_blocks_the_next(connection):
    reserve(connection, "lost", 0.7)
    ledger.update_spent(connection, "lost", 0.01)
    ledger.mark_unconfirmed(connection, "lost", "")
    assert ledger.committed(connection, "fake") == (0, 0.7)
    with pytest.raises(Refused, match="may still be running"):
        reserve(connection, "next", 0.1)


def test_simulated_dollars_never_count_as_real_ones(connection):
    spend(connection, GPU_BUDGET_USD, "fake")
    reserve(connection, "real", 1.0, "modal")
    assert ledger.committed(connection, "modal") == (0, 1.0)


def test_the_worst_price_covers_startup_the_time_limit_and_shutdown(connection):
    plan = estimate.plan(
        estimate.past(connection),
        model=catalogue.DEFAULT_MODEL,
        settings=STARTING_SETTINGS.model_copy(update={"gpu": "L4"}),
        rows=[{"question": "Hello there", "answer": "👋"}] * 200,
        system="",
        scoring=estimate.Span.exactly(300),
    )
    train = plan["jobs"][0]
    rented = STARTING_SETTINGS.model_copy(update={"gpu": "L4"})
    for job in [train]:
        seconds = STARTUP_MAX_SECONDS + job["max_seconds"] + SCALEDOWN_SECONDS + GUARD_LATE_SECONDS
        assert job["worst_usd"] == pytest.approx(seconds * catalogue.most_usd_per_second(rented), abs=1e-4)
    assert [job["worst_usd"] > 0 for job in plan["jobs"]] == [True, False, False]
    assert plan["expected_usd"] < plan["worst_usd"]


def test_the_price_step_refuses_when_the_budget_is_nearly_gone(studio):
    pipeline_id = studio.create()
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    spend(studio.connection, GPU_BUDGET_USD - 0.10)
    studio.advance(pipeline_id)
    plan = studio.step(pipeline_id, "price")["outputs"]
    assert not plan["allowed"]
    with pytest.raises(Refused, match=r"only \$0\.10 is left"):
        studio.approve_price(pipeline_id)
    assert studio.ledger()[1:] == []


def test_an_amount_that_changed_since_the_page_was_read_is_refused(studio):
    pipeline_id = studio.create()
    studio.advance(pipeline_id)
    studio.approve_examples(pipeline_id)
    studio.advance(pipeline_id)
    decision = {"settings": studio.step(pipeline_id, "price")["outputs"]["settings"], "approved_usd": 0.01}
    with pytest.raises(Refused, match="price changed"):
        engine.decide(studio.connection, studio.paths, studio.trainer, pipeline_id, "price", decision)


def test_a_double_click_approves_once(studio):
    pipeline_id = studio.to_training()
    with pytest.raises(Refused, match="not waiting"):
        studio.approve_price(pipeline_id)


def test_the_number_of_loops_is_bounded(studio):
    with pytest.raises(Refused, match="1 to 4 versions"):
        studio.create(loops=5)


def test_stand_in_examples_cannot_reach_a_real_gpu(studio):
    with pytest.raises(Refused, match="in the simulation"):
        engine.create(
            studio.connection,
            studio.paths,
            project_id="emoji",
            trainer="real",
            writer="stand-in",
            model=catalogue.DEFAULT_MODEL,
            new_examples=25,
            max_loops=1,
            writer_model="claude-sonnet-5-6",
            pilot_model="claude-sonnet-5-6",
            claude_ceiling_usd=0.0,
            settings=STARTING_SETTINGS,
            score_tests=True,
            keep_weights=False,
            benchmarks=[],
            focus="",
        )


def test_an_unknown_model_is_refused(studio):
    with pytest.raises(StudioError, match="checked models"):
        catalogue.model("someone/huge-70b")


def test_every_paid_job_is_settled_with_its_measured_time(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    entries = studio.ledger()
    assert [entry["step"] for entry in entries] == ["train", "export", "score"]
    assert all(entry["state"] == "settled" for entry in entries)
    assert 0 < entries[0]["spent_usd"] < entries[0]["reserved_usd"]
    assert [entry["spent_usd"] for entry in entries[1:]] == [0, 0]


def test_a_job_that_hangs_is_stopped_by_its_age(studio, monkeypatch):
    monkeypatch.setenv("STUDIO_FAKE_FAULT", "hang")
    monkeypatch.setenv("STUDIO_FAKE_SPEED", "50")
    monkeypatch.setattr(gpu_job, "most_paid_seconds", lambda max_seconds: 1)
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "failed"
    assert "passed its time limit" in studio.pipeline(pipeline_id)["reason"]
    assert studio.ledger()[0]["state"] == "settled"


def test_accepting_the_last_proposal_adds_one_round_that_still_waits_for_its_approvals(studio):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    offered = engine.next_version(studio.connection, studio.paths, studio.pipeline(pipeline_id))
    assert offered == {"claude_usd": 0.0, "new_examples": 25, "refusal": ""}
    with pytest.raises(Refused, match="Check it again"):
        engine.accept(studio.connection, studio.paths, pipeline_id, claude_usd=1.0, new_examples=25)
    engine.accept(
        studio.connection, studio.paths, pipeline_id, claude_usd=offered["claude_usd"], new_examples=25
    )
    assert studio.advance(pipeline_id) == "waiting"
    assert studio.pipeline(pipeline_id)["loop"] == 2
    assert studio.step(pipeline_id, "approve")["status"] == "waiting"
    assert studio.step(pipeline_id, "train")["status"] == "todo"
    with pytest.raises(Refused, match="no proposal left"):
        engine.accept(studio.connection, studio.paths, pipeline_id, claude_usd=0.0, new_examples=25)


def test_a_run_never_grows_past_the_most_rounds(studio, monkeypatch):
    pipeline_id = studio.to_training()
    assert studio.advance(pipeline_id) == "done"
    monkeypatch.setattr(engine, "MAX_LOOPS", 1)
    with pytest.raises(Refused, match="no proposal left"):
        engine.accept(studio.connection, studio.paths, pipeline_id, claude_usd=0.0, new_examples=25)


def claude_spent(connection, usd: float) -> None:
    connection.execute(
        "INSERT INTO ledger VALUES (?, 'claude', 'old', 1, 'write', 'settled', ?, ?, '', ?, ?)",
        (f"claude-{usd}", usd, usd, now(), now()),
    )


@pytest.fixture
def replaced_claude(monkeypatch):
    """Lets a simulated run name Claude as its writer. No step is advanced, so nothing is called."""
    monkeypatch.setattr("studio.claude_cli.is_replaced", lambda: True)


def claude_run(studio, examples: int) -> str:
    most = claude_ceiling(
        new_examples=examples,
        max_loops=1,
        writer="claude",
        writer_model="claude-sonnet-5-6",
        pilot_model="claude-sonnet-5-6",
        waiting=0,
    )
    return studio.create(writer="claude", examples=examples, ceiling=most)


def test_a_run_that_could_pass_the_limit_of_claude_is_refused_before_it_exists(studio, replaced_claude):
    claude_spent(studio.connection, CLAUDE_LIMIT_USD - 1.00)
    with pytest.raises(Refused, match=r"only \$1.00 is left of the studio's \$10.00 limit"):
        claude_run(studio, 200)
    assert studio.connection.execute("SELECT COUNT(*) FROM pipelines").fetchone()[0] == 0
    claude_run(studio, 100)


def test_a_run_already_approved_keeps_its_own_limit_and_counts_against_the_next(studio, replaced_claude):
    first = claude_run(studio, 200)
    held = CLAUDE_LIMIT_USD - ledger.claude_left(studio.connection, "claude")
    assert held == pytest.approx(studio.pipeline(first)["config"]["claude_ceiling_usd"])
    claude_spent(studio.connection, CLAUDE_LIMIT_USD)
    assert studio.pipeline(first)["status"] == "running"
    with pytest.raises(Refused, match="Ask for fewer new examples"):
        claude_run(studio, 0)


def test_after_the_writing_only_the_proposal_is_held_for_an_open_run(studio, replaced_claude):
    first = claude_run(studio, 200)
    studio.connection.execute(
        "UPDATE steps SET status = 'done' WHERE pipeline_id = ? AND name IN ('write', 'check')", (first,)
    )
    assert ledger.claude_left(studio.connection, "claude") == pytest.approx(
        CLAUDE_LIMIT_USD - CLAUDE_READ_USD["claude-sonnet-5-6"]
    )


def test_the_simulation_is_never_refused_for_the_limit_of_claude(studio):
    claude_spent(studio.connection, CLAUDE_LIMIT_USD)
    studio.create(examples=1000)
