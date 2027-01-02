"""The simulated machine: `python -m studio.trainer.fake_gpu <folder>`. Its clock runs faster by `speed`."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

from studio_gpu import checkpoints, methods
from studio_gpu.inside import FIRST, points
from studio_gpu.report import claim
from studio_gpu.train import (
    ALL_STEPS,
    ENDING_SECONDS,
    MAC_SAVES_EVERY_SECONDS,
    NO_PROGRESS,
    OUT_OF_TIME,
)

from studio import model_file
from studio.games import player
from studio.games.rules import MOST_INVALID_IN_A_ROW
from studio.swarms import group
from studio.trainer import fake_activations, fake_games
from studio.trainer.benchmark_job import Counted
from studio.trainer.local import asked_in
from studio.trainer.score_job import Parts
from studio.trainer.swarm_job import converse

BOOT_SECONDS = 25
MODEL_LOAD_SECONDS = 20
SIMULATED_CHECKPOINT = {"bytes": 276_000_000, "kept_bytes": 64_000_000}
SIMULATED_MEMORY_GB = 24
SKILLS = {"original": 0.03, "prompt": 0.62, "grammar": 1.0, "examples": 1.0, "thinking": 1.0}
MEANINGS = {
    "original": 0.8,
    "prompt": 0.84,
    "grammar": 0.85,
    "examples": 0.9,
    "thinking": 0.92,
    "trained": 0.93,
    "reference": 0.98,
}
GENERAL_SHARES = {"original": 0.74, "trained": 0.72}
BENCHMARK_SHARES = {
    "arc-easy": GENERAL_SHARES,
    "gsm8k": {"original": 0.62, "trained": 0.41},
    "mmlu": {"original": 0.55, "trained": 0.54},
    "ifeval": {"original": 0.66, "trained": 0.79},
    "belebele": {"original": 0.71, "trained": 0.52},
    "crafting": {"original": 0.07, "trained": 0.6},
}
WRONG_ANSWER = "E"
LOST_GAME = "\n".join([WRONG_ANSWER] * MOST_INVALID_IN_A_ROW)
MEMORISES_AFTER = 0.7
SAMPLES_PER_RUN = 5
ANSWER_SECONDS = 0.12
JUDGE_WRONG = 0.06
SWARM_LOAD_SECONDS = 2
INSIDE_BLOCKS = 16
INSIDE_ANSWER_SECONDS = 0.02
WORDS = ("Sure! Here is", "I think that", "Bien sûr, voici", "Of course,", "It depends on")
SMALL_WORDS = """
river basket bridge lantern whistle maple harbour ticket window garden violin pepper blanket kettle
ladder market orchard pocket ribbon saddle teapot tunnel velvet wagon willow anchor bakery candle desert
engine feather glacier hammer island jungle kitchen lemon marble needle oyster parade quarry rocket
sandwich thunder umbrella valley walnut yellow zebra acorn bucket cactus dolphin ember falcon
"""
SMALL_TALK = tuple(SMALL_WORDS.split())
PICTURES = tuple("🧺🍓🌞🎈🎁🍕🚲🌳🎵🐝🏀🎨📚🧀🍉🚀🌙🔥💧🍪🐢🌵🎯")
FALLBACK = ("👍", "✨", "🤔", "🙂", "🌍", "💡", "📌")


class Machine:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        job = json.loads((folder / "job.json").read_text())
        self.job, self.spec, self.speed, self.fault = job, job["spec"], job["speed"], job["fault"]
        self.elapsed = 0.0
        self.random = random.Random(job["id"])
        self.out = (folder / "events.jsonl").open("a", encoding="utf-8")

    def spend(self, seconds: float) -> None:
        self.elapsed += seconds
        time.sleep(seconds / self.speed)
        if self.elapsed > self.job["max_seconds"]:
            self.send("log", line="Time limit reached. The machine stops.")
            raise SystemExit("the job passed its time limit")

    def send(self, kind: str, **payload) -> None:
        self.out.write(json.dumps({"type": kind, "elapsed": round(self.elapsed, 2), **payload}) + "\n")
        self.out.flush()

    def finish(self, result: dict) -> None:
        partial = self.folder / "result.partial"
        partial.write_text(json.dumps(result))
        partial.replace(self.folder / "result.json")


def pictures(question: str) -> str:
    from studio.writer import STAND_IN_SUBJECTS

    found = [
        emoji for pairs in STAND_IN_SUBJECTS.values() for word, emoji in pairs if word in question.lower()
    ]
    return "".join(found[:3])


def answer(rng: random.Random, question: str, skill: float) -> str:
    """`skill` is the chance of an emoji-only answer."""
    emoji = pictures(question) or "".join(rng.sample(FALLBACK, k=rng.choice((1, 2, 3))))
    if rng.random() < skill:
        return emoji
    return f"{rng.choice(WORDS)} {emoji}" if rng.random() < 0.5 else f"{rng.choice(WORDS)} a short answer."


def attempt(rng: random.Random, form: str, question: str, right: str, skill: float) -> str:
    """`right` is the right answer, for the forms that the simulation can't draw by itself."""
    if form == "emoji":
        return answer(rng, question, skill)
    return right if rng.random() < skill else f"{rng.choice(WORDS)} a short answer."


def simulated_weights(path: Path) -> None:
    """A file with the shape of the real one and a single number in it."""
    place = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
    header = json.dumps({"simulated.lora_A.default.weight": place}).encode()
    path.write_bytes(len(header).to_bytes(checkpoints.HEADER_LENGTH_BYTES, "little") + header + bytes(4))


def train(machine: Machine) -> dict:
    spec, rng = machine.spec, machine.random
    settings = spec["settings"]
    machine.send("phase", name="Starting the machine")
    machine.send("log", line="Simulated machine. No GPU is used and nothing is billed.")
    machine.spend(BOOT_SECONDS)
    machine.send("phase", name="Loading the model")
    machine.send("log", line=f"Loading {spec['model']} on a simulated {machine.job['gpu']}")
    machine.spend(MODEL_LOAD_SECONDS)
    machine.send("phase", name="Training")
    total = spec["total_steps"]
    seconds = spec["seconds_per_step"] * rng.uniform(0.85, 1.1)
    memory = SIMULATED_MEMORY_GB
    sample_at = {round(total * part / (SAMPLES_PER_RUN - 1)) for part in range(SAMPLES_PER_RUN)}
    validate_every = max(1, total // settings["checks"])
    speed = 1.0 + math.log10(settings["learning_rate"] / 2e-4) * 0.4
    loss = validation = 0.0
    kept_step, kept_loss, sampled = 0, math.inf, set()
    lowest, without_progress, ended, first = math.inf, 0, ALL_STEPS, 0
    saves = settings["method"] != methods.FULL
    right = {
        row["history"][place - 1]["content"]: row["history"][place]["content"]
        for row in spec["validation"]
        for place in row.get("learned", ())
    } | {row["question"]: row["answer"] for row in spec["validation"]}
    left_off = checkpoints.latest(spec, machine.folder.parent) if saves else None
    if left_off is not None:
        state = left_off[1]
        first, sampled = state["step"], set(state["sampled"])
        lowest = math.inf if state["lowest"] is None else state["lowest"]
        without_progress = state["without_progress"]
        kept_step = state["kept_step"]
        kept_loss = math.inf if state["kept_loss"] is None else state["kept_loss"]
        machine.send("resumed", step=first)
        machine.send("log", line=f"Goes on from step {first}")

    def skill_after(step: int) -> float:
        passes = settings["epochs"] * step / total
        return min(0.985, 0.80 + 0.045 * passes + len(spec["train"]) / 4000)

    def save(step: int) -> None:
        folder = machine.folder / checkpoints.FOLDER / f"{checkpoints.PREFIX}{step}"
        folder.mkdir(parents=True)
        state = {
            "step": step,
            "loss": loss,
            "validation": validation,
            "skill": skill_after(step),
            "lowest": None if lowest == math.inf else lowest,
            "without_progress": without_progress,
            "kept_step": kept_step,
            "kept_loss": kept_loss if kept_step else None,
            "sampled": sorted(sampled),
        }
        for name in methods.ADAPTER_FILES:
            (folder / name).write_text("Simulated file. It holds no adapter.\n")
        if kept_step:
            simulated_weights(folder / checkpoints.KEPT_NAME)
        checkpoints.write(folder, state, spec=spec)
        machine.send("checkpoint", step=step, **SIMULATED_CHECKPOINT)

    def sample(step: int) -> None:
        sampled.add(step)
        skill = 0.05 + 0.92 * (1 - math.exp(-3.5 * step / total * speed))
        asked = [probe if isinstance(probe, str) else probe["question"] for probe in spec["probes"]]
        items = [{"question": q, "answer": attempt(rng, spec["form"], q, right[q], skill)} for q in asked]
        machine.spend(len(items) * ANSWER_SECONDS)
        machine.send("sample", step=step, items=items)

    if not first:
        sample(0)
    saved_at = machine.elapsed
    for step in range(first + 1, total + 1):
        machine.spend(seconds)
        if machine.fault == "hang" and step > total // 3:
            machine.send("log", line="The simulated job stopped answering.")
            while True:
                machine.spend(5)
        if machine.fault == "crash" and step > total // 3:
            raise RuntimeError("CUDA out of memory (simulated)")
        progress = step / total
        loss = 0.42 + 2.7 * math.exp(-4.2 * progress * speed) + rng.gauss(0, 0.05) * (1.4 - progress)
        event = {
            "step": step,
            "total": total,
            "loss": round(max(0.05, loss), 4),
            "tokens_per_second": round(spec["tokens_per_step"] / seconds * rng.uniform(0.95, 1.05)),
            "gpu_percent": round(rng.uniform(88, 98)),
            "memory_gb": round(memory * 0.41 + progress * 0.4, 1),
            "memory_total_gb": memory,
        }
        late = machine.elapsed + ENDING_SECONDS > spec["most_seconds"]
        checked = step % validate_every == 0 or step == total or late
        if checked:
            memorised = max(0.0, progress - MEMORISES_AFTER)
            validation = 0.55 + 2.5 * math.exp(-3.8 * progress * speed) + memorised + rng.gauss(0, 0.015)
            event["validation_loss"] = round(validation, 4)
            better = validation < lowest
            lowest = min(lowest, validation)
            without_progress = 0 if better else without_progress + 1
            if step < total and late:
                ended = OUT_OF_TIME
            elif step < total and settings["patience"] and without_progress >= settings["patience"]:
                ended = NO_PROGRESS
            last = step == total or ended != ALL_STEPS
            if better if settings["keep"] == "lowest_validation_loss" else last:
                kept_step, kept_loss = step, validation
        machine.send("metric", **event)
        if step in sample_at:
            sample(step)
        if ended != ALL_STEPS:
            machine.send("log", line=f"Stopped at step {step}")
            break
        due = machine.job["gpu"] == "mac" and machine.elapsed - saved_at > MAC_SAVES_EVERY_SECONDS
        if saves and step < total and (checked or due):
            save(step)
            saved_at = machine.elapsed
    machine.send("phase", name="Saving")
    if kept_step not in sampled:
        sample(kept_step)
    machine.spend(4)
    skill = skill_after(total)
    files = methods.files(settings["method"])
    for name in files:
        (machine.folder / name).write_text("Simulated file. It holds no adapter.\n")
    return {
        "loss": round(loss, 4),
        "validation_loss": round(kept_loss, 4),
        "last_validation_loss": round(validation, 4),
        "kept_step": kept_step,
        "steps": step,
        "planned_steps": total,
        "ended": ended,
        "resumed_from": first,
        "seconds_per_step": round(seconds, 4),
        "examples_per_second": round(settings["batch_size"] / seconds, 2),
        "training_seconds": round((step - first) * seconds, 1),
        "tokens_per_step": spec["tokens_per_step"],
        "readings_per_step": spec["readings_per_step"],
        "peak_memory_gb": round(memory * 0.41 + 0.4, 1),
        "trained_parameters": 0,
        "files": list(files),
        "skill": skill,
    }


def _read(rng: random.Random, row: dict, chance: float) -> list[str]:
    """Two simulated readings of one answer. They disagree now and then, as the real judge does."""
    if rng.random() < chance:
        return [row["meaning"]] * 2
    return [rng.choice([row["meaning"], *row["wrong"]]), rng.choice(row["wrong"])]


def _break(rng: random.Random, row: dict, reply: str, rules: int) -> list[int]:
    """The rules that a simulated judge finds broken. Now and then it is wrong, as the real one."""
    right = (reply == row["reference"]) != (rng.random() < JUDGE_WRONG)
    return [] if right else [rng.randint(1, rules)]


def score(machine: Machine) -> dict:
    rng, spec, measured = machine.random, machine.spec, []
    skills = {**SKILLS, "trained": spec["skill"]}
    machine.send("phase", name="Starting the machine")
    machine.spend(BOOT_SECONDS)
    for task in spec["tasks"]:
        name, count = task["variant"]["name"], len(task["questions"])
        machine.send("phase", name=f"{task['variant']['label']}: {task['label']}")
        machine.spend(count * ANSWER_SECONDS)
        given, kept = task.get("given"), {one["index"]: one["reply"] for one in task.get("kept", ())}
        replies = (
            [reply["answer"] for reply in given]
            if given
            else [
                attempt(rng, spec["form"], question["prompt"], right, skills[name])
                for question, right in zip(task["questions"], task["right"], strict=True)
            ]
        )
        answers = [
            kept.get(index, {"answer": reply, "finished": True}) for index, reply in enumerate(replies)
        ]
        replies = [one["answer"] for one in answers]
        read = (
            [_read(rng, row, MEANINGS[name]) for row in task["rows"]]
            if not task["rules"]
            else [
                _break(rng, row, reply, len(task["rules"]))
                for row, reply in zip(task["rows"], replies, strict=True)
            ]
        )
        measured.append(
            {
                "key": task["key"],
                "answers": answers,
                "seconds": 0.0 if "given" in task else round(count * ANSWER_SECONDS, 1),
                "meaning": [float(not broken) for broken in read]
                if task["rules"]
                else [
                    sum(choice == row["meaning"] for choice in chosen) / len(chosen)
                    for row, chosen in zip(task["rows"], read, strict=True)
                ]
                or None,
                "read": read or None,
                "judged_seconds": len(read) * ANSWER_SECONDS,
            }
        )
    checked = {
        name: _made_up(spec["general"]["task"], name, GENERAL_SHARES[name])
        for name in spec["general"]["subjects"]
    }
    return {"measured": measured, "general": checked}


def _made_up(task: dict, name: str, share: float) -> dict:
    """An answer each time a question is asked. Every model draws its own."""
    wrong = LOST_GAME if task["kind"] == "game" else WRONG_ANSWER
    answers = [
        {
            "answer": right if random.Random(f"{task['id']}{name}{index}").random() < share else wrong,
            "finished": True,
        }
        for index, right in enumerate(task["right"])
    ]
    return {"answers": answers, "seconds": round(len(answers) * ANSWER_SECONDS, 1)}


def inside(machine: Machine) -> dict:
    """Curves of a plausible shape, all made up."""
    spec, kinds = machine.spec, ["conv", "full_attention"] * (INSIDE_BLOCKS // 2)
    count = len(kinds)
    machine.send("phase", name="Loading both models")
    machine.spend(MODEL_LOAD_SECONDS)
    machine.send("model", kinds=kinds, window=None, conv=3)
    done, measured = {(side, size) for side, size in spec["done"]}, 0
    machine.send("phase", name="Measuring")
    for side, size in points(count):
        if (side, size) in done:
            continue
        machine.spend(len(spec["rows"]) * INSIDE_ANSWER_SECONDS)
        part = size / count
        skill = 0.1 + 0.85 * (part**2 if side == FIRST else part**0.5)
        replies = [
            attempt(
                random.Random(f"{side if size else FIRST}{index}"),
                spec["form"],
                row["question"],
                row["answer"],
                skill,
            )
            for index, row in enumerate(spec["rows"])
        ]
        whole = side == FIRST and size == count
        pieces = [[byte.encode().hex(" ").upper() for byte in replies[index]] for index in spec["shown"]]
        machine.send(
            "point",
            side=side,
            blocks=size,
            answers=[{"answer": reply, "finished": True} for reply in replies],
            **({"pieces": pieces, "prompt_tokens": [40] * len(pieces)} if whole else {}),
        )
        measured += 1
        if machine.fault == "crash" and measured > count // 2:
            raise RuntimeError("out of memory (simulated)")
    return {
        "points": measured,
        "seconds": round(machine.elapsed, 1),
        "job_seconds": round(machine.elapsed, 1),
        "memory_gb": SIMULATED_MEMORY_GB / 2,
    }


def export(machine: Machine) -> dict:
    for phase, seconds in (("Merging the weights", 40), ("Converting to GGUF", 50), ("Compressing", 30)):
        machine.send("phase", name=phase)
        machine.spend(seconds)
    content = model_file.simulated()
    (machine.folder / "model.gguf").write_bytes(content)
    return {"file": "model.gguf", "bytes": len(content)}


def benchmark(machine: Machine) -> dict:
    """Made-up answers. The trained model gets a little better at rules and a little worse at the rest."""
    measured = 0
    for subject in machine.spec["subjects"]:
        machine.send("phase", name=f"Loading {subject['label']}")
        machine.spend(MODEL_LOAD_SECONDS)
        for task in machine.spec["tasks"]:
            if task["id"] not in subject["keys"]:
                continue
            machine.send("phase", name=f"{task['name']}: {subject['label']}")
            if machine.spec.get("read_on_disk"):
                seconds = _on_disk(machine, task, subject)
                machine.send("measured", benchmark=task["id"], subject=subject["name"], seconds=seconds)
                measured += 1
                continue
            half = len(task["questions"]) // 2
            for asked in (half, len(task["questions"])):
                machine.spend(half * ANSWER_SECONDS)
                machine.send("progress", done=asked, total=len(task["questions"]))
            told = _made_up(task, subject["name"], BENCHMARK_SHARES[task["id"]][subject["name"]])
            machine.send("measured", benchmark=task["id"], subject=subject["name"], **told)
            measured += 1
            if machine.fault == "crash":
                raise RuntimeError("out of memory (simulated)")
    return {"measured": measured}


def _on_disk(machine: Machine, task: dict, subject: dict) -> float:
    """Answers that stay in their part, one line for each finished game, as the real job leaves them."""
    parts, key = Parts(Path(machine.spec["parts"])), subject["keys"][task["id"]]
    name = f"{key}-answers"
    if (known := parts.load(name)) is not None:
        return known["seconds"]
    if task["kind"] != "game":
        made = _made_up(task, subject["name"], BENCHMARK_SHARES[task["id"]]["trained"])
        parts.save(name, made)
        return made["seconds"]
    lines = Counted(parts.path(f"{name}.jsonl"), machine, len(task["questions"]))
    calls = {line["index"]: line["calls"] for line in lines.found}
    for index, game, said in fake_games.play(task, subject, fault=machine.fault, seed=key, known=calls):
        machine.spend(fake_games.GAME_SECONDS)
        calls[index] = said
        won = player.outcome(game["book"], game["task"], said).won
        lines.add({"index": index, "calls": said, "won": won})
        if machine.fault == "crash" and len(calls) > len(task["questions"]) // 2:
            raise RuntimeError("out of memory (simulated)")
    lines.close()
    seconds = round(len(calls) * fake_games.GAME_SECONDS, 1)
    answers = [{"answer": "\n".join(calls[index]), "finished": True} for index in range(len(calls))]
    parts.save(name, {"answers": answers, "seconds": seconds})
    return seconds


class FakeModels:
    """Models that open in the time a real one takes, and write made-up messages."""

    def __init__(self, machine: Machine) -> None:
        self._machine, self._agents, self._ready_at, self._count = machine, [], {}, 0

    def look_ahead(self, agents: list[dict]) -> None:
        for agent in group.here(agents):
            self._ready_at.setdefault(agent["file"], self._machine.elapsed + SWARM_LOAD_SECONDS)

    def ready(self, agents: list[dict]) -> bool:
        self.look_ahead(agents)
        return all(self._machine.elapsed >= self._ready_at[file] for file in group.files(agents))

    def settle(self, agents: list[dict]) -> None:
        for agent in group.here(agents):
            if (
                self._machine.fault == "full"
                and agent["file"] not in group.files(self._agents)
                and self._agents
            ):
                group.refuse_if_too_big({**agent, "memory_gb": agent["memory_gb"] + 1}, 0.5)
        self._agents = agents
        self._ready_at = dict.fromkeys(group.files(agents), 0.0)

    def write(self, seat: int, *_) -> tuple[str, bool]:
        rng, way = self._machine.random, self._agents[seat]["way"]
        self._count += 1
        if self._machine.fault == "crash" and self._count > len(self._agents) * 2:
            raise RuntimeError("out of memory (simulated)")
        if way == "emoji":
            return "".join(rng.sample(PICTURES, k=3)), True
        if way == "tool_call":
            minutes = {"tool": "set_timer", "arguments": {"minutes": rng.randrange(1, 600)}}
            return json.dumps(minutes), True
        return f" {' '.join(rng.sample(SMALL_TALK, k=9)).capitalize()}.", True


def swarm(machine: Machine) -> dict:
    """The real rules of a conversation, with made-up messages in place of the models."""
    models, agents = FakeModels(machine), machine.spec["agents"]
    for agent in group.here(agents):
        machine.send("phase", name=f"Waking up {agent['name']}")
        machine.spend(SWARM_LOAD_SECONDS)
    models.settle(agents)
    machine.send("phase", name="Talking")
    ready = machine.elapsed
    return converse(
        machine.spec,
        models.write,
        machine.send,
        machine.spend,
        lambda: None,
        lambda: machine.elapsed - ready,
        lambda: asked_in(machine.folder),
        models,
    )


def activations(machine: Machine) -> dict:
    return fake_activations.activations(machine, ["conv", "full_attention"] * (INSIDE_BLOCKS // 2))


JOBS = {
    "train": train,
    "score": score,
    "export": export,
    "inside": inside,
    "activations": activations,
    "benchmark": benchmark,
    "swarm": swarm,
}


def main() -> None:
    folder = Path(sys.argv[1])
    if not claim(folder, str(os.getpid())):
        sys.exit("this job was cancelled before it started")
    machine = Machine(folder)
    machine.finish(JOBS[machine.job["kind"]](machine))
    machine.send("log", line="Done.")


if __name__ == "__main__":
    main()
