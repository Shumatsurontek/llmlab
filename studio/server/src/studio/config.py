from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

HOME_VARIABLE = "STUDIO_HOME"
PROJECTS_VARIABLE = "STUDIO_PROJECTS"
TRAINER_VARIABLE = "STUDIO_TRAINER"
TRAINERS = ("real", "fake")
SIMULATED_FOLDER = "simulated"


@dataclass(frozen=True, kw_only=True)
class Paths:
    home: Path
    projects: Path

    @property
    def database(self) -> Path:
        return self.home / "studio.db"

    @property
    def lock(self) -> Path:
        return self.home / "worker.lock"

    @property
    def tools(self) -> Path:
        return self.home / "tools"

    @property
    def parts(self) -> Path:
        """Answers and judgements that a stopped scoring has already finished."""
        return self.home / "scoring"

    @property
    def own_projects(self) -> Path:
        """Use cases the person made. Those that come with the studio stay in `projects`."""
        return self.home / "projects"

    def holding(self, project_id: str) -> Path:
        """The folder a use case is in. One that comes with the studio can't be hidden by another."""
        built_in = (self.projects / project_id / "project.toml").is_file()
        return self.projects if built_in else self.own_projects

    @property
    def traces(self) -> Path:
        """Conversations the person dropped. They stay here until the person deletes them."""
        return self.home / "traces"

    def base_gguf(self, model_id: str, revision: str) -> Path:
        return self.home / "models" / f"{model_id.split('/')[-1]}-{revision[:8]}-q8.gguf"

    def run_dir(self, pipeline_id: str, loop: int) -> Path:
        return self.home / "pipelines" / pipeline_id / f"loop-{loop}"


def load_paths() -> Paths:
    """Simulated runs live in their own folder, so that nothing can mix them with real ones."""
    home = Path(os.environ.get(HOME_VARIABLE) or Path.home() / ".llmlab-studio").expanduser()
    if trainer_name() == "fake":
        home = home / SIMULATED_FOLDER
    projects = Path(os.environ.get(PROJECTS_VARIABLE) or Path(__file__).parents[3] / "projects")
    assert projects.is_dir(), f"projects directory {projects} does not exist"
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    return Paths(home=home, projects=projects)


def trainer_name() -> str:
    name = os.environ.get(TRAINER_VARIABLE) or "real"
    assert name in TRAINERS, f"{TRAINER_VARIABLE} must be one of {TRAINERS}, got {name!r}"
    return name
