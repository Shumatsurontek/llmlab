"""What the project has produced: its data versions, its trained models and their measured results."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
from pathlib import Path
from statistics import fmean

from studio import best_prompt, catalogue, chat, examples, longer, measure, model_file, other_prompts, pilot
from studio.asked import before
from studio.benchmarks import offered, results
from studio.config import Paths
from studio.db import dumps
from studio.errors import Refused, StudioError
from studio.projects import Project, Test, load_project
from studio.settings import STARTING_SETTINGS, ending, recipe, saved

ASIDE = "aside"
REWRITING = threading.Lock()


def outputs(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> dict[str, dict]:
    rows = connection.execute(
        """SELECT name, outputs FROM steps WHERE pipeline_id = ? AND loop = ?
           AND status IN ('done', 'skipped')""",
        (pipeline_id, loop),
    ).fetchall()
    return {row["name"]: saved(row["outputs"]) for row in rows}


def version_of(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> int | None:
    """Known once it is trained, or as soon as it is approved beside others."""
    row = connection.execute(
        "SELECT number FROM versions WHERE pipeline_id = ? AND loop = ?", (pipeline_id, loop)
    ).fetchone()
    return None if row is None else row["number"]


def undecided(connection: sqlite3.Connection) -> set[str]:
    """The runs whose scores stay hidden, because another version of their comparison has none yet."""
    rows = connection.execute(
        """SELECT pipeline_id FROM side_by_side_runs WHERE group_id IN (
               SELECT r.group_id FROM side_by_side_runs r JOIN pipelines p ON p.id = r.pipeline_id
               JOIN side_by_side s ON s.id = r.group_id
               WHERE p.status IN ('running', 'waiting') AND s.kept = '')"""
    ).fetchall()
    return {row["pipeline_id"] for row in rows}


def _scoring(connection: sqlite3.Connection) -> set[tuple[str, int]]:
    """The versions whose model is still on its way to its scores."""
    rows = connection.execute(
        """SELECT DISTINCT s.pipeline_id, s.loop FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE s.name IN ('export', 'score') AND s.status = 'running' AND p.status = 'running'"""
    ).fetchall()
    return {(row["pipeline_id"], row["loop"]) for row in rows}


def _full_weights(paths: Paths, pipeline_id: str, loop: int, settings: dict) -> Path | None:
    """The weights that a full fine-tuning kept. They weigh as much as the model, unlike an add-on."""
    folder = paths.run_dir(pipeline_id, loop) / "adapter"
    whole = catalogue.method(settings["method"]).whole_model
    return folder if whole and folder.is_dir() else None


def _bytes_in(folder: Path | None) -> int:
    return 0 if folder is None else sum(path.stat().st_size for path in folder.iterdir())


def _file(exported: dict) -> dict:
    """The model file as it is on this Mac now. The prompt is read in the file itself. A damaged file says so
    on its own version, and leaves the scores of the others readable."""
    path = Path(exported["path"]) if exported.get("path") else None
    if path is None or not path.is_file():
        return {
            "bytes": exported.get("bytes"),
            "path": None,
            "on_this_mac": False,
            "prompt_in_file": None,
            "file_problem": "",
        }
    found = {"bytes": path.stat().st_size, "path": str(path), "on_this_mac": True}
    try:
        return found | {"prompt_in_file": model_file.carried_prompt(path), "file_problem": ""}
    except StudioError as error:
        return found | {"prompt_in_file": None, "file_problem": str(error)}


def models(connection: sqlite3.Connection, paths: Paths, project: Project) -> list[dict]:
    """Every trained model with where it comes from, newest first."""
    rows = connection.execute(
        """SELECT v.number, s.pipeline_id, s.loop, s.ended_at, s.seconds, p.config FROM versions v
           JOIN steps s ON s.pipeline_id = v.pipeline_id AND s.loop = v.loop AND s.name = 'train'
           AND s.status = 'done' JOIN pipelines p ON p.id = v.pipeline_id
           WHERE v.project = ? ORDER BY v.number DESC""",
        (project.id,),
    ).fetchall()
    scoring, hidden = _scoring(connection), undecided(connection)
    found = []
    for row in rows:
        steps = outputs(connection, row["pipeline_id"], row["loop"])
        if row["pipeline_id"] in hidden:
            steps.pop("score", None)
        trained, data, exported = steps["train"], steps["approve"], steps.get("export", {})
        settings = steps["price"]["settings"]
        cost = connection.execute(
            """SELECT COALESCE(SUM(CASE WHEN account IN ('modal', 'fake') THEN spent_usd END), 0) AS gpu,
                      COALESCE(SUM(CASE WHEN account = 'claude' THEN spent_usd END), 0) AS claude
               FROM ledger WHERE pipeline_id = ? AND loop = ?""",
            (row["pipeline_id"], row["loop"]),
        ).fetchone()
        checked = steps.get("score", {}).get("validation")
        if checked is not None and checked.get("rule") != measure.ASIDE_RULE:
            checked = None
        made = {
            **{name: row[name] for name in ("pipeline_id", "loop")},
            **{"model": json.loads(row["config"])["model"], "train_job": trained["job"]},
        }
        told = row["pipeline_id"] not in hidden
        taken = results.outside(connection, paths, project, made) if told else []
        found.append(
            {
                **made,
                "version": row["number"],
                "goes_on_from": json.loads(row["config"]).get("mistakes", {}).get("version"),
                "trained_at": row["ended_at"],
                "settings": settings,
                "machine": catalogue.gpu(settings["gpu"]).name,
                "data": {key: data[key] for key in ("version", "train", "validation", "approved_by_person")},
                "training_seconds": row["seconds"],
                "loss": trained["loss"],
                "validation_loss": trained["validation_loss"],
                "kept_step": trained["kept_step"],
                "steps": trained["steps"],
                "ending": ending(trained, settings),
                "peak_memory_gb": trained.get("peak_memory_gb"),
                "aside": None if checked is None else _on_aside(checked, project),
                "outside": taken,
                "lost": results.lost(taken),
                "games": results.whole_games(project, row["number"], taken),
                **_file(exported),
                "weights_here": any(
                    (paths.run_dir(row["pipeline_id"], row["loop"]) / "adapter").glob("*.safetensors")
                ),
                "weights_bytes": _bytes_in(_full_weights(paths, row["pipeline_id"], row["loop"], settings)),
                "state": "scored"
                if steps.get("score", {}).get("tests")
                else "scored aside"
                if "score" in steps
                else "scoring"
                if (row["pipeline_id"], row["loop"]) in scoring or not told
                else "not scored",
                "gpu_usd": cost["gpu"],
                "claude_usd": cost["claude"],
            }
        )
    return found


WEAK_TOPICS = 2
CHANGED = "The comparison has changed: the best prompt was chosen again, on messages kept aside."


def _weak_topics(answers: list[dict], project: Project) -> list[str]:
    """The types that a version surely misses more, on the messages kept aside and never on a test."""
    groups: dict[str, list[float]] = {}
    for answer in answers:
        groups.setdefault(answer["topic"], []).append(answer["share"])
    found = [topic for topic in measure.surely_weak(groups) if topic in project.topic_labels]
    return sorted(found, key=lambda topic: sum(groups[topic]) / len(groups[topic]))[:WEAK_TOPICS]


def _on_aside(checked: dict, project: Project) -> dict:
    """The score on the messages kept aside from training. It is never a score on a test."""
    questions = len(checked["answers"])
    share = checked["metrics"][project.main_metric]
    low, high = measure.interval(share * questions, questions)
    weak = _weak_topics(checked["answers"], project)
    return {"score": share, "low": low, "high": high, "questions": questions, "weak": weak}


def _aside_answers(connection: sqlite3.Connection, entry: dict) -> list[dict]:
    return outputs(connection, entry["pipeline_id"], entry["loop"])["score"]["validation"]["answers"]


def _methods(entries: list[dict], answers: dict[str, list[dict]]) -> list[dict]:
    """The same settings trained with several seeds, averaged message by message and compared with the usual
    method. One training alone says little about a method, so it is left out."""
    groups: dict[tuple, list[dict]] = {}
    for entry in entries:
        groups.setdefault((entry["model"], dumps(recipe(entry["settings"]))), []).append(entry)
    several = [group for group in groups.values() if len({entry["settings"]["seed"] for entry in group}) > 1]
    means = [
        [
            {"share": sum(row["share"] for row in rows) / len(rows)}
            for rows in zip(*(answers[entry["train_job"]] for entry in group), strict=True)
        ]
        for group in several
    ]
    usual = max(
        (
            index
            for index, group in enumerate(several)
            if group[0]["settings"]["method"] == STARTING_SETTINGS.method
        ),
        key=lambda index: len(several[index]),
        default=None,
    )
    if usual is None or len(several) < 2:
        return []
    found = []
    for index, (group, mean) in enumerate(zip(several, means, strict=True)):
        score = sum(row["share"] for row in mean) / len(mean)
        low, high = measure.interval(score * len(mean), len(mean))
        found.append(
            {
                "settings": group[0]["settings"],
                "usual": index == usual,
                "versions": sorted(entry["version"] for entry in group),
                "score": score,
                "low": low,
                "high": high,
                "training_seconds": sum(entry["training_seconds"] for entry in group) / len(group),
                "peak_memory_gb": max((entry["peak_memory_gb"] or 0 for entry in group), default=0) or None,
                "against": None if index == usual else measure.versus(mean, means[usual]),
            }
        )
    return found


def versions(
    connection: sqlite3.Connection, paths: Paths, project: Project, *, on: str, data_version: int | None
) -> dict:
    """Trained versions measured on one set of messages, with the gap between any two of them.

    `on` is a test, or the messages kept aside from training. The two are never shown together, and the
    messages kept aside only compare versions made from the same set of examples. `on` can also be the whole
    games of a use case made from games.
    """
    entries, sets = models(connection, paths, project), []
    game = offered.game_of(project.suggested_benchmarks)
    if on == ASIDE:
        entries = [entry for entry in entries if entry["aside"] is not None]
        sets = sorted({entry["data"]["version"] for entry in entries}, reverse=True)
        chosen = data_version or (entries[0]["data"]["version"] if entries else None)
        entries = [entry for entry in entries if entry["data"]["version"] == chosen]
        answers = {entry["train_job"]: _aside_answers(connection, entry) for entry in entries}
        found = {entry["train_job"]: entry["aside"] for entry in entries}
        about = {"name": "Messages kept aside", "questions": len(next(iter(answers.values()), []))}
    elif game is not None and on == game.id:
        chosen, answers, found = None, {}, {}
        for entry in entries:
            key = results.keys(paths, entry, game)[measure.TRAINED]
            measured = measure.find(connection, key)
            if measured is not None:
                answers[entry["train_job"]] = measured["answers"]
                won = sum(row["share"] for row in measured["answers"])
                low, high = measure.interval(won, len(measured["answers"]))
                share = won / len(measured["answers"])
                found[entry["train_job"]] = {"score": share, "low": low, "high": high, "key": key}
        about = {"name": game.name, "questions": offered.GAMES}
    else:
        test = next((test for test in project.tests if test.id == on), None)
        if test is None:
            raise StudioError(f"There is no test {on!r}")
        chosen, answers, found, limits = None, {}, {}, longer.limits_kept(connection, project)
        for entry in entries:
            own = longer.as_asked(project, limits, entry["train_job"])
            key = measure.key(
                own,
                model=entry["model"],
                test=test,
                name=measure.TRAINED,
                train_job=entry["train_job"],
                rule=project.rule_version,
            )
            measured = measure.find(connection, key)
            if measured is not None:
                row = _row(measured, len(test.rows), own)
                answers[entry["train_job"]] = measured["answers"]
                found[entry["train_job"]] = {
                    "score": row["metrics"][project.main_metric],
                    **{name: row[name] for name in ("low", "high", "key")},
                }
        about = {"name": test.name, "questions": len(test.rows)}
    return {
        "on": on,
        **about,
        "data_version": chosen,
        "data_versions": sets,
        "methods": _methods([entry for entry in entries if entry["train_job"] in found], answers)
        if on == ASIDE
        else [],
        "waiting": [entry["version"] for entry in entries if entry["train_job"] not in found],
        "versions": [
            {
                **entry,
                **found[entry["train_job"]],
                "gaps": {
                    other: measure.versus(answers[entry["train_job"]], theirs)
                    for other, theirs in answers.items()
                    if other != entry["train_job"]
                },
            }
            for entry in entries
            if entry["train_job"] in found
        ],
    }


def games_between(connection: sqlite3.Connection, paths: Paths, project: Project, pair: list[dict]) -> dict:
    """The gap between two versions, game by game. Nothing when one of them hasn't played."""
    game = offered.game_of(project.suggested_benchmarks)
    assert game is not None, f"{project.id} isn't made from games"
    both = [measure.find(connection, results.keys(paths, one, game)[measure.TRAINED]) for one in pair]
    if None in both:
        return {}
    return measure.versus(*(one["answers"] for one in both))


def _idle_model(connection: sqlite3.Connection, paths: Paths, pipeline_id: str, loop: int) -> Path:
    path = paths.run_dir(pipeline_id, loop) / "model.gguf"
    busy = connection.execute(
        "SELECT 1 FROM pipelines WHERE id = ? AND status = 'running' AND loop = ?", (pipeline_id, loop)
    ).fetchone()
    if busy is not None:
        raise Refused("This run is still working with its model. Stop it, or wait for its end.")
    if not path.is_file():
        raise StudioError("This model is not on this Mac")
    return path


def add_prompt(
    connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int
) -> dict:
    """Puts the project's system prompt in a model file made before the studio did it. Same weights."""
    if not REWRITING.acquire(blocking=False):
        raise Refused("Another model file is being written. Wait for it.")
    try:
        path = _idle_model(connection, paths, pipeline_id, loop)
        chat.POOL.close(path)
        return {"bytes": model_file.add_prompt(path, project.training_prompt)}
    finally:
        REWRITING.release()


def _learned_from(connection: sqlite3.Connection, pipeline_id: str, loop: int) -> bool:
    """Whether this version plays for a run, or its next one is being made."""
    return (
        connection.execute(
            """SELECT 1 FROM pipelines WHERE status IN ('running', 'waiting')
               AND json_extract(config, '$.mistakes.pipeline_id') = ?
               AND json_extract(config, '$.mistakes.loop') = ?""",
            (pipeline_id, loop),
        ).fetchone()
        is not None
    )


def delete_model(connection: sqlite3.Connection, paths: Paths, pipeline_id: str, loop: int) -> dict:
    """Deletes the model file, and the weights of a full fine-tuning if they were kept. Its scores, data and
    settings stay, so the history remains readable."""
    path = _idle_model(connection, paths, pipeline_id, loop)
    if _learned_from(connection, pipeline_id, loop):
        raise Refused("A run is learning from this version's mistakes. Stop it, or wait for its end.")
    if connection.execute(
        """SELECT 1 FROM (SELECT pipeline_id, loop, status FROM insides
                          UNION ALL SELECT pipeline_id, loop, status FROM activations
                          UNION ALL SELECT pipeline_id, loop, status FROM benchmark_jobs)
           WHERE pipeline_id = ? AND loop = ? AND status IN ('waiting', 'running')""",
        (pipeline_id, loop),
    ).fetchone():
        raise Refused("This version is being measured. Stop the measure, or wait for its end.")
    chat.POOL.close(path)
    settings = outputs(connection, pipeline_id, loop)["price"]["settings"]
    weights = _full_weights(paths, pipeline_id, loop, settings)
    size = path.stat().st_size + _bytes_in(weights)
    path.unlink()
    if weights is not None:
        shutil.rmtree(weights)
    return {"freed_bytes": size}


def _row(entry: dict, total: int, project: Project) -> dict:
    low, high = measure.interval(entry["metrics"][project.main_metric] * total, total)
    return {
        "key": entry["key"],
        "metrics": entry["metrics"],
        "low": low,
        "high": high,
        "seconds": entry["seconds"],
        "timed": entry["timed"],
        "judge": entry["judge"],
        "measured_at": entry["created_at"],
        "wrong": sum(answer["share"] == 0 for answer in entry["answers"]),
        "cut": measure.cut(entry["answers"], project.answer["max_tokens"]),
        "stopped": measure.stopped(entry["answers"]),
        "filled": measure.filled(project, entry["variant"], entry["answers"]),
        "thoughts_cut": measure.thoughts_cut(entry["answers"]),
        "length": round(fmean(len(answer["answer"]) for answer in entry["answers"])),
    }


def _line_key(project: Project, line: dict, test: Test) -> str:
    if line["kind"] == measure.REFERENCE:
        return measure.reference_key(project, test, project.rule_version)
    return measure.key(
        project,
        model=line["model"],
        test=test,
        name=line["kind"],
        train_job=line["train_job"],
        rule=project.rule_version,
    )


def _recipe(project: Project, name: str) -> dict:
    used = measure.variant(project, name)
    return {
        "system": used["system"],
        "examples": used["examples"],
        "forced": bool(used["grammar"]),
        "thinking_tokens": used["thinking_tokens"],
    }


def _flattered(connection: sqlite3.Connection, project: Project, entries: list[dict]) -> dict[str, str]:
    """Versions that owe something to a proposal made when Claude still read the tests by type of message."""
    rows = connection.execute(
        """SELECT s.pipeline_id, s.loop + 1 AS loop FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE p.project = ? AND s.name = 'propose' AND s.status = 'done'
           AND json_extract(s.inputs, '$.chosen_on') IS NULL AND s.loop < p.loop""",
        (project.id,),
    ).fetchall()
    followed = {(row["pipeline_id"], row["loop"]) for row in rows}
    if not followed:
        return {}
    asked = {
        row["question"]
        for run, loop in followed
        for row in connection.execute(
            "SELECT question FROM examples WHERE project = ? AND batch_id = ? AND status = 'approved'",
            (project.id, f"{run}-{loop}"),
        )
    }
    held = {
        version: sum(
            row["question"] in asked and not row["validation"]
            for row in data_version(connection, project, version)["rows"]
        )
        for version in {entry["data"]["version"] for entry in entries}
    }
    found = {}
    for entry in entries:
        count, whole = held[entry["data"]["version"]], entry["data"]["train"]
        some = f"{count:,} of its {whole:,} examples"
        if (entry["pipeline_id"], entry["loop"]) in followed:
            what = f"its settings and {some} come" if count else "its settings come"
        elif count:
            what = f"{some} come"
        else:
            continue
        found[entry["train_job"]] = (
            f"The score of version {entry['version']} may be flattered: {what} from a proposal that had read "
            "scores by type on these tests."
        )
    return found


def _lost_with(lines: list[dict]) -> dict[str, str]:
    """For each method, the newest version that it made worse outside its use case, as a sentence."""
    losers = [line for line in lines if line["kind"] == measure.TRAINED and line["lost"]]
    return {
        line["settings"]["method"]: f"{line['label']} used "
        f"{catalogue.method(line['settings']['method']).name.replace('Full', 'full')} and "
        f"{line['lost']['said']}."
        for line in sorted(losers, key=lambda line: line["version"])
    }


def game_of(project: Project) -> dict | None:
    """The whole games that compare the versions, when one right answer says little about the result."""
    game = offered.game_of(project.suggested_benchmarks)
    return None if game is None else {"id": game.id, "name": game.name, "games": offered.GAMES}


def _general(paths: Paths, lines: list[dict]) -> dict:
    """The general questions of every line, all asked the same way: four times as soon as one version was, or
    else once. A line measured the other way has no score here, and says why."""
    today, total = offered.rule(offered.GENERAL), len(measure.general_rows(paths.projects))
    asked = [line.pop("asked") for line in lines]
    new = any(
        found.get(today) is not None
        for line, found in zip(lines, asked, strict=True)
        if line["kind"] == measure.TRAINED
    )
    used = today if new else offered.ONCE
    for line, found in zip(lines, asked, strict=True):
        entry = found.get(used)
        share = None if entry is None else measure.general_share(entry)
        line["general"] = share
        line["general_range"] = None if share is None else measure.interval(share * total, total)
        line["general_old"] = entry is None and found.get(offered.ONCE) is not None
    reach = [
        one["gap"]["detectable"]
        for line in lines
        for one in line.get("outside", [])
        if not one["gap"]["certain"]
    ]
    return {"questions": total, "once": not new, "unseen": measure.unseen(max(reach)) if reach else ""}


def _comparison_of(connection: sqlite3.Connection, project: Project, line: dict) -> tuple[dict | None, dict]:
    """How the best prompt was chosen when this version was compared, so that a page and its run agree. Then,
    for each test, what the comparison said before that choice, when it has changed."""
    row = connection.execute(
        """SELECT outputs FROM steps WHERE pipeline_id = ? AND loop = ? AND name = 'compare'
           AND status = 'done'""",
        (line["pipeline_id"], line["loop"]),
    ).fetchone()
    if row is None:
        return best_prompt.chosen(connection, project, line["model"]), {}
    told = json.loads(row["outputs"])
    return measure.how_chosen(told["tests"][0]), {
        test["id"]: f"{CHANGED} Before: {measure.lower(said)}."
        for then, test in _chosen_again(told)
        for said in [measure.verdict(then["versus"]["gain"], certain=then["versus"]["certain"])]
    }


def _chosen_again(compared: dict) -> list[tuple[dict, dict]]:
    """The tests whose best prompt was first chosen on the test itself, then on messages kept aside."""
    pairs = zip(compared.get("before", compared)["tests"], compared["tests"], strict=True)
    return [
        (then, test)
        for then, test in pairs
        if (was := measure.how_chosen(then))
        and (now := measure.how_chosen(test))
        and was["on"] == measure.ON_TEST != now["on"]
    ]


def benchmark(connection: sqlite3.Connection, paths: Paths, project: Project) -> dict:
    """One line per way to use each original model and per trained version, on every test."""
    trained = {entry["train_job"]: entry for entry in models(connection, paths, project)}
    flattered = _flattered(connection, project, list(trained.values()))
    used = list(dict.fromkeys(entry["model"] for entry in trained.values()))
    hidden, limits = undecided(connection), longer.limits_kept(connection, project)
    estimated = longer.partly_estimated(connection, project)
    lines = []
    for model in used:
        base = paths.base_gguf(model, catalogue.model(model).revision)
        for name in measure.baselines(project, model):
            lines.append(
                {
                    "kind": name,
                    "label": measure.label(project, name),
                    "model": model,
                    "bytes": base.stat().st_size if base.is_file() else None,
                    "train_job": "",
                }
            )
    lines += [
        {
            "kind": measure.TRAINED,
            "label": f"Version {entry['version']}",
            "model": entry["model"],
            "bytes": entry["bytes"],
            "train_job": job,
            "version": entry["version"],
            "pipeline_id": entry["pipeline_id"],
            "loop": entry["loop"],
            "gpu_usd": entry["gpu_usd"],
            "claude_usd": entry["claude_usd"],
            "examples": entry["data"]["train"],
            "data_version": entry["data"]["version"],
            "machine": entry["machine"],
            "training_seconds": entry["training_seconds"],
            "kept_step": entry["kept_step"],
            "steps": entry["steps"],
            "ending": entry["ending"],
            "state": entry["state"],
            "settings": entry["settings"],
            "peak_memory_gb": entry["peak_memory_gb"],
            "aside": entry["aside"],
            "outside": entry["outside"],
            "lost": entry["lost"],
            "games": entry["games"],
            "flattered": flattered.get(job, ""),
        }
        for job, entry in trained.items()
    ]
    reference = {"kind": measure.REFERENCE, "label": measure.REFERENCE_LABEL}
    lines.append({**reference, "model": "", "bytes": None, "train_job": ""})
    for line in lines:
        line["tests"], line["verdicts"], line["so_far"], line["changed"] = {}, {}, {}, {}
        own = longer.as_asked(project, limits, line["train_job"])
        if line["kind"] == measure.TRAINED:
            chosen, changed = _comparison_of(connection, project, line)
        for test in project.tests:
            entry = measure.find(connection, _line_key(own, line, test))
            if entry is not None:
                line["tests"][test.id] = {
                    **_row(entry, len(test.rows), own),
                    "about": (line["label"], line["model"], test.id) in estimated,
                }
                if line["kind"] == measure.TRAINED:
                    others = {
                        name: measure.find(
                            connection,
                            _line_key(project, {**line, "kind": name, "train_job": ""}, test),
                        )
                        for name in measure.baselines(project, line["model"])
                    }
                    if others[measure.PLAIN] is None:
                        continue
                    found = {name: one for name, one in others.items() if one} | {measure.TRAINED: entry}
                    names = (*others, measure.TRAINED)
                    told = measure.against_prompts(project, found, names, chosen)
                    if measure.compared_with_best(told):
                        best = found[told["best"]]["metrics"][project.main_metric]
                        least = results.least_to_show(best, len(test.rows))
                        line["verdicts"][test.id] = {
                            **told,
                            "least_to_show": least,
                            "less_right": results.less_right(
                                project, test, line["label"], entry, others.get(results.ORIGINAL)
                            ),
                        }
                        line["changed"] |= {name: said for name, said in changed.items() if name == test.id}
                    else:
                        line["so_far"][test.id] = told["so_far"]["said"]
        alone = line["kind"] in ("original", measure.TRAINED) and line.get("pipeline_id") not in hidden
        checked = {"model": line["model"], "train_job": line["train_job"]}
        line["asked"] = {
            by: measure.find(connection, measure.general_key(paths.projects, **checked, asked_by=by))
            for by in (offered.ONCE, offered.rule(offered.GENERAL))
            if alone
        }
    general = _general(paths, lines)
    judges = [found["judge"] for line in lines for found in line["tests"].values()]
    for line in lines:
        line["general_gap"] = next(
            (one["gap"] for one in line.get("outside", []) if one["id"] == measure.GENERAL_TEST), None
        )
    return {
        "lost_with": _lost_with(lines),
        "others": {
            model: other_prompts.view(connection, project, model)
            for model in used
            if any(
                line["model"] == model and line["kind"] == measure.TRAINED and line["tests"] for line in lines
            )
        },
        "main_metric": project.main_metric,
        "main_test": project.main_test,
        "answer_tokens": project.answer["max_tokens"],
        "left_out": next(filter(None, (measure.left_out(project, model) for model in used)), ""),
        "game": game_of(project),
        "models": [{"id": known.id, "name": known.name} for known in catalogue.MODELS],
        "metrics": project.metric_labels,
        "columns": project.metric_columns,
        "rule": project.score_rule,
        "correction": project.correction,
        "judge": measure.reader_name(project)
        if project.ruled
        else next(iter(judges), measure.reader_name(project)),
        "prompts": {name: _recipe(project, name) for name in measure.BASELINES},
        "tests": [
            {
                "id": test.id,
                "name": test.name,
                "note": test.note,
                "caution": test.caution,
                "questions": len(test.rows),
            }
            for test in project.tests
        ],
        "general": {
            "name": measure.GENERAL_NAME,
            "note": measure.GENERAL_NOTE,
            "guessing": measure.GENERAL_GUESSING,
            **general,
        },
        "lines": [line for line in lines if line["tests"] or line["kind"] == measure.TRAINED],
    }


def measurement(connection: sqlite3.Connection, paths: Paths, key: str) -> dict:
    """Every answer of one measurement, with what it should have meant."""
    entry = measure.find(connection, key)
    if entry is None:
        raise StudioError("There is no such measurement")
    project = load_project(paths.holding(entry["project"]), entry["project"])
    test = next((test for test in project.tests if test.id == entry["test"]), None)
    if test is None:
        raise StudioError("This measurement has no answers to read")
    return {
        **{name: entry[name] for name in ("key", "model", "variant", "test", "judge", "metrics", "seconds")},
        "label": measure.label(project, entry["variant"]),
        "pipeline_id": entry["pipeline_id"],
        "loop": entry["loop"],
        "old_rule": entry["rule"] != project.rule_version,
        "answers": measure.with_reference(project, test, entry["answers"]),
    }


def against(connection: sqlite3.Connection, key: str, other: str) -> dict:
    """Any two set-ups on the same test, message by message."""
    ours, theirs = measure.find(connection, key), measure.find(connection, other)
    if ours is None or theirs is None:
        raise StudioError("There is no such measurement")
    if (ours["project"], ours["test"]) != (theirs["project"], theirs["test"]):
        raise StudioError("These two measurements are not on the same test")
    if ours["rule"] != theirs["rule"]:
        raise StudioError("These two measurements were not scored by the same rule")
    return measure.versus(ours["answers"], theirs["answers"])


def _gaps(compared: dict) -> list[pilot.Gap]:
    """The comparisons that a diagnosis talks about, the main test first."""
    general, versus = compared["general"], measure.general_gap(compared["general"])
    tests = sorted(compared["tests"], key=lambda test: test["id"] != compared["main_test"])
    return [
        *(
            pilot.Gap(
                named=(test["name"].lower(), *(["main test"] if test["id"] == compared["main_test"] else [])),
                certain=test["versus"]["certain"],
                fact=f"{test['name']}, against the best prompt. "
                f"{measure.verdict(test['versus']['gain'], certain=test['versus']['certain'])}.",
            )
            for test in tests
            if measure.compared_with_best(test) and test["id"] not in compared.get("first_answer", [])
        ),
        pilot.Gap(
            named=("general", "other abilities"),
            certain=versus["certain"],
            fact=f"General questions, {general['original']:.0%} then {general['trained']:.0%}. "
            f"{measure.verdict(versus['gain'], certain=versus['certain'])}.",
        ),
    ]


def _games_gap(project: Project, taken: list[dict]) -> list[pilot.Gap]:
    """The whole games, which a diagnosis speaks about first when they compare the versions."""
    game = offered.game_of(project.suggested_benchmarks)
    found = next((one for one in taken if game is not None and one["id"] == game.id), None)
    if found is None:
        return []
    gap = found["gap"]
    said = measure.verdict(gap["gain"], certain=gap["certain"])
    return [
        pilot.Gap(named=("game",), certain=gap["certain"], fact=f"Whole games, against the original. {said}.")
    ]


def corrections(
    connection: sqlite3.Connection, paths: Paths, project: Project, pipeline_id: str, loop: int
) -> list[str]:
    """What a stored proposal was told and the studio now measures or judges differently."""
    steps = outputs(connection, pipeline_id, loop)
    if not {"train", "compare", "propose"} <= steps.keys():
        return []
    aside, main = steps["score"]["validation"], steps["score"]["main_metric"]
    pipeline = connection.execute("SELECT config FROM pipelines WHERE id = ?", (pipeline_id,)).fetchone()
    model, compared, found = json.loads(pipeline["config"])["model"], steps["compare"], []
    said = steps["propose"].get("diagnosis")
    version = {"pipeline_id": pipeline_id, "loop": loop, "train_job": steps["train"]["job"], "model": model}
    gaps = [
        *_games_gap(project, results.outside(connection, paths, project, version)),
        *_gaps({**compared, **compared.get("before", {})}),
    ]
    start = gaps[0] if {"game", "main test"} & set(gaps[0].named) else None
    if said:
        found += [
            f"Claude's text says something else than the measures. {fact}"
            for fact in pilot.overclaims(said, gaps, start=start)
        ]
    for test in compared["tests"]:
        if test["id"] in compared.get("first_answer", []) and measure.compared_with_best(test):
            gap = test["versus"]
            found.append(
                f"This was written before the best prompt was known. On the {measure.lower(test['name'])}, "
                f"against the best prompt: {measure.verdict(gap['gain'], certain=gap['certain'])}."
            )
    for _, test in _chosen_again(compared):
        best = next(row["label"] for row in test["rows"] if row["name"] == test["best"])
        found.append(
            f"When this was written, the best prompt was chosen on the {measure.lower(test['name'])} itself. "
            f"Chosen on {test['messages']} messages kept aside, it is “{best}”: "
            f"{measure.verdict(test['versus']['gain'], certain=test['versus']['certain'])}."
        )
    told = compared["general"]
    by = told.get("asked_by", offered.ONCE)
    today = [
        measure.find(connection, measure.general_key(paths.projects, model=model, train_job=job, asked_by=by))
        for job in ("", steps["train"]["job"])
    ]
    if all(today):
        before = [told["original"], told["trained"]]
        after = [measure.general_share(entry) for entry in today]
        if before != after:
            found.append(
                f"The general questions were unfair to the original model, and corrected since. They said "
                f"{before[0]:.0%}, then {before[1]:.0%} after training. They now say "
                f"{after[0]:.0%}, then {after[1]:.0%}."
            )
    if "before" in aside:
        found.append(
            f"The score on the messages kept aside was too generous and was corrected since: it said "
            f"{aside['before'][main]:.0%} and now says {aside['metrics'][main]:.0%}."
        )
    told = compared.get("before", compared)
    test = next(test for test in told["tests"] if test["id"] == told["main_test"])
    now = next(test for test in compared["tests"] if test["id"] == compared["main_test"])
    scores = [
        next(row["metrics"][main] for row in version["rows"] if row["name"] == measure.TRAINED)
        for version in (test, now)
    ]
    if scores[0] != scores[1]:
        why = "Your rules changed since" if project.ruled else "Numbers are now compared exactly"
        found.append(
            f"{why}. The score on the {measure.lower(test['name'])} was {scores[0]:.1%} "
            f"and is now {scores[1]:.1%}."
        )
    if "tests_cut" in steps["score"]:
        found += _thought_again(told, compared, main)
    keys = {row["name"]: row["key"] for row in now["rows"]}
    if not measure.compared_with_best(test) or not measure.compared_with_best(now):
        return found
    rivals = {test["best"]: ("versus", "the best prompt")}
    if test["fast"] != test["best"]:
        rivals[test["fast"]] = ("versus_fast", "the best prompt without thinking")
    for name, (field, label) in rivals.items():
        if measure.find(connection, keys[measure.TRAINED]) is None:
            continue
        gap = against(connection, keys[measure.TRAINED], keys[name])
        if gap["certain"] != test[field]["certain"]:
            points = f"{abs(gap['gain']) * 100:.0f} points between this version and {label}"
            found.append(
                f"The gap of {points} was called a tie. By today's rule it is real."
                if gap["certain"]
                else f"The gap of {points} was called real. By today's rule it could be chance."
            )
    return found


def _score_of(test: dict, name: str, main: str) -> float | None:
    return next((row["metrics"][main] for row in test["rows"] if row["name"] == name), None)


def _thought_again(told: dict, compared: dict, main: str) -> list[str]:
    """What a prompt with thinking says once its answers are no longer cut, on each test where it moved."""
    found = []
    for first, last in zip(told["tests"], compared["tests"], strict=True):
        cut, whole = (_score_of(test, "thinking", main) for test in (first, last))
        if cut is None or whole is None or cut == whole or not measure.compared_with_best(last):
            continue
        best = next(row["label"] for row in last["rows"] if row["name"] == last["best"])
        verdict = measure.verdict(last["versus"]["gain"], certain=last["versus"]["certain"])
        found.append(
            f"On the {measure.lower(first['name'])}, the prompt with thinking was unfairly cut, "
            f"and was measured again: {cut:.0%} before, {whole:.0%} now. "
            f"The best prompt is “{best}”. {verdict}."
        )
    return found


def _runs_of_each_set(connection: sqlite3.Connection, project: Project) -> dict[int, dict]:
    """The run that first used each set, with the examples its checks kept out."""
    rows = connection.execute(
        """SELECT s.pipeline_id, s.loop, s.outputs FROM steps s JOIN pipelines p ON p.id = s.pipeline_id
           WHERE s.name = 'approve' AND s.status = 'done' AND p.project = ?
           ORDER BY p.created_at DESC, s.loop DESC""",
        (project.id,),
    ).fetchall()
    found = {}
    for row in rows:
        outputs = json.loads(row["outputs"])
        found[outputs["version"]] = {
            "pipeline_id": row["pipeline_id"],
            "loop": row["loop"],
            "left_out": outputs["left_out"],
        }
    return found


def data(connection: sqlite3.Connection, project: Project) -> dict:
    rows = connection.execute(
        """SELECT version, sha, train, validation, approved_by_person, summary, created_at FROM datasets
           WHERE project = ? ORDER BY version DESC""",
        (project.id,),
    ).fetchall()
    made_by = _runs_of_each_set(connection, project)
    return {
        "versions": [
            {
                **dict(row),
                "summary": json.loads(row["summary"]),
                "made_by": made_by.get(row["version"], {"pipeline_id": None, "loop": None, "left_out": 0}),
            }
            for row in rows
        ],
        "tests": [
            {
                "id": test.id,
                "name": test.name,
                "note": test.note,
                "caution": test.caution,
                "main": test.id == project.main_test
                and offered.game_of(project.suggested_benchmarks) is None,
                "rows": [
                    {
                        "prompt": row["prompt"],
                        **before(row),
                        "kind": project.categories[row["cat"]],
                        "meaning": row.get("meaning", ""),
                        "reference": row.get("reference", ""),
                    }
                    for row in test.rows
                ],
            }
            for test in project.tests
        ],
        "topics": project.topic_labels,
    }


def data_version(connection: sqlite3.Connection, project: Project, version: int) -> dict:
    row = connection.execute(
        "SELECT * FROM datasets WHERE project = ? AND version = ?", (project.id, version)
    ).fetchone()
    if row is None:
        raise StudioError(f"There is no version {version} of these examples")
    kept = json.loads(row["rows"])
    return {
        **{
            name: row[name]
            for name in ("version", "sha", "train", "validation", "approved_by_person", "created_at")
        },
        "summary": json.loads(row["summary"]),
        "rows": [{**entry, "validation": examples.is_aside(entry)} for entry in kept],
    }
