from __future__ import annotations

from llmlab.cli import EXIT_BLOCKED, EXIT_OK, main


def test_queue_status_reports_idle(isolated_cache, capsys):
    assert main(["queue", "status"]) == EXIT_OK
    assert capsys.readouterr().out.strip() == "idle"


def test_run_on_a_missing_experiment_exits_blocked_with_the_reason(tmp_path, capsys):
    assert main(["run", str(tmp_path / "core-missing")]) == EXIT_BLOCKED
    assert "blocked: FileNotFoundError" in capsys.readouterr().err
