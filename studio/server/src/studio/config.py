from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

HOME_VARIABLE = "STUDIO_HOME"
PROJECTS_VARIABLE = "STUDIO_PROJECTS"
TRAINER_VARIABLE = "STUDIO_TRAINER"
PREVIEW_VARIABLE = "STUDIO_PREVIEW"
PREVIEW_OFF = "Claude and Modal are off in this preview, so that nothing is spent."
TRAINING_OFF = "Training is off in this preview, because it would share this Mac with your studio."
TRAINERS = ("real", "fake")
SIMULATED_FOLDER = "simulated"
PROJECT_FILE = "project.toml"
GAME_FILE = "game.toml"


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
        folder = self.projects / project_id
        built_in = (folder / PROJECT_FILE).is_file() or (folder / GAME_FILE).is_file()
        return self.projects if built_in else self.own_projects

    @property
    def games(self) -> Path:
        """Versions of a game that were trained outside the studio and that the person added."""
        return self.home / "games"

    @property
    def traces(self) -> Path:
        """Conversations the person dropped. They stay here until the person deletes them."""
        return self.home / "traces"

    @property
    def datasets(self) -> Path:
        """What was read about public datasets, so that one opens again at once and offline."""
        return self.home / "datasets"

    @property
    def dataset_rows(self) -> Path:
        """The rows drawn from public datasets, so that a studio that starts again downloads nothing twice."""
        return self.datasets / "rows"

    @property
    def trending(self) -> Path:
        """The last list of trending datasets, with its date."""
        return self.home / "trending.json"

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


def previewing() -> bool:
    """A copy of the data to look at: whatever costs money is closed."""
    return os.environ.get(PREVIEW_VARIABLE) == "1"


def training_off(trainer: str) -> str:
    """Why no run can go on here, or nothing. Each studio has its own queue, so two could train at once
    on one Mac. A simulated run loads no model."""
    return TRAINING_OFF if previewing() and trainer != "fake" else ""


def trainer_name() -> str:
    name = os.environ.get(TRAINER_VARIABLE) or "real"
    assert name in TRAINERS, f"{TRAINER_VARIABLE} must be one of {TRAINERS}, got {name!r}"
    return name
