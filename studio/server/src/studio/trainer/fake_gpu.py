"""The simulated machine: `python -m studio.trainer.fake_gpu <folder>`. Its clock runs faster by `speed`."""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

from studio_gpu import methods
from studio_gpu.inside import FIRST, points
from studio_gpu.report import claim

from studio import model_file

BOOT_SECONDS = 25
MODEL_LOAD_SECONDS = 20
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
MEMORISES_AFTER = 0.7
SAMPLES_PER_RUN = 5
ANSWER_SECONDS = 0.12
INSIDE_BLOCKS = 16
INSIDE_ANSWER_SECONDS = 0.02
VALIDATIONS_PER_RUN = 8
WORDS = ("Sure! Here is", "I think that", "Bien sûr, voici", "Of course,", "It depends on")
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
    validate_every = max(1, total // VALIDATIONS_PER_RUN)
    speed = 1.0 + math.log10(settings["learning_rate"] / 2e-4) * 0.4
    loss = validation = 0.0
    kept_step, kept_loss, sampled = 0, math.inf, set()
    right = {row["question"]: row["answer"] for row in spec["validation"]}

    def sample(step: int) -> None:
        sampled.add(step)
        skill = 0.05 + 0.92 * (1 - math.exp(-3.5 * step / total * speed))
        asked = [probe if isinstance(probe, str) else probe["question"] for probe in spec["probes"]]
        items = [{"question": q, "answer": attempt(rng, spec["form"], q, right[q], skill)} for q in asked]
        machine.spend(len(items) * ANSWER_SECONDS)
        machine.send("sample", step=step, items=items)

    sample(0)
    for step in range(1, total + 1):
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
        if step % validate_every == 0 or step == total:
            memorised = max(0.0, progress - MEMORISES_AFTER)
            validation = 0.55 + 2.5 * math.exp(-3.8 * progress * speed) + memorised + rng.gauss(0, 0.015)
            event["validation_loss"] = round(validation, 4)
            lowest = settings["keep"] == "lowest_validation_loss"
            if (lowest and validation < kept_loss) or (not lowest and step == total):
                kept_step, kept_loss = step, validation
        machine.send("metric", **event)
        if step in sample_at:
            sample(step)
    machine.send("phase", name="Saving")
    if kept_step not in sampled:
        sample(kept_step)
    machine.spend(4)
    skill = min(0.985, 0.80 + 0.045 * settings["epochs"] + len(spec["train"]) / 4000)
    files = methods.files(settings["method"])
    for name in files:
        (machine.folder / name).write_text("Simulated file. It holds no adapter.\n")
    return {
        "loss": round(loss, 4),
        "validation_loss": round(kept_loss, 4),
        "last_validation_loss": round(validation, 4),
        "kept_step": kept_step,
        "steps": total,
        "seconds_per_step": round(seconds, 4),
        "examples_per_second": round(settings["batch_size"] / seconds, 2),
        "training_seconds": round(total * seconds, 1),
        "tokens_per_step": spec["tokens_per_step"],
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


def score(machine: Machine) -> dict:
    rng, spec, measured = machine.random, machine.spec, []
    skills = {**SKILLS, "trained": spec["skill"]}
    machine.send("phase", name="Starting the machine")
    machine.spend(BOOT_SECONDS)
    for task in spec["tasks"]:
        name, count = task["variant"]["name"], len(task["questions"])
        machine.send("phase", name=f"{task['variant']['label']}: {task['label']}")
        machine.spend(count * ANSWER_SECONDS)
        replies = task.get("given") or [
            attempt(rng, spec["form"], question["prompt"], right, skills[name])
            for question, right in zip(task["questions"], task["right"], strict=True)
        ]
        read = [_read(rng, row, MEANINGS[name]) for row in task["rows"]]
        measured.append(
            {
                "key": task["key"],
                "answers": [{"answer": reply, "finished": True} for reply in replies],
                "seconds": 0.0 if "given" in task else round(count * ANSWER_SECONDS, 1),
                "meaning": [
                    sum(choice == row["meaning"] for choice in chosen) / len(chosen)
                    for row, chosen in zip(task["rows"], read, strict=True)
                ]
                or None,
                "read": read or None,
            }
        )
    asked = len(spec["general"]["rows"])
    checked = {name: round(asked * GENERAL_SHARES[name]) for name in spec["general"]["subjects"]}
    return {"measured": measured, "general": checked}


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


JOBS = {"train": train, "score": score, "export": export, "inside": inside}


def main() -> None:
    folder = Path(sys.argv[1])
    if not claim(folder, str(os.getpid())):
        sys.exit("this job was cancelled before it started")
    machine = Machine(folder)
    machine.finish(JOBS[machine.job["kind"]](machine))
    machine.send("log", line="Done.")


if __name__ == "__main__":
    main()
