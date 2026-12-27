"""The models of a conversation belong to its job, which goes on when the studio closes and ends them itself.
Here are ended those of a job that was killed, and no others."""

from __future__ import annotations

from pathlib import Path

from studio import llama

JOB = "studio.trainer.swarm_job"
MARK = "conversation-"


def mark(job_id: str) -> str:
    return f"{MARK}{job_id}"


def _dead(jobs: Path) -> list[int]:
    """Models opened by a conversation of this studio that no process runs any more. The list of processes is
    read once, so a job and its models are seen at the same moment."""
    running = llama.commands()
    alive = {command.rsplit("/", 1)[-1] for command in running.values() if JOB in command}
    found = []
    for pid, command in running.items():
        job_id = llama.mark_in(command).removeprefix(MARK)
        ours = llama.mark_in(command).startswith(MARK) and (jobs / job_id).is_dir()
        if ours and job_id not in alive:
            found.append(pid)
    return found


def end_dead(home: Path) -> int:
    return llama.end_all(lambda: _dead(home / "jobs"))
