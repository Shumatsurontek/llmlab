"""Fine-tuning with TRL, on CUDA or on an Apple GPU, from the recipe Liquid publishes for LFM3."""

from __future__ import annotations

import math
import platform
import re
import subprocess
import time
from collections.abc import Iterable
from pathlib import Path

from studio_gpu import checkpoints, methods, turns
from studio_gpu.report import Report

SHORT_TOKENS = 256
LONG_TOKENS = 1024
WHOLE_TOKENS = 4096
LONG_PIECES = 4
MAX_EXAMPLES = 20_000
MAX_EPOCHS = 10
WARMUP_SHARE = 0.05
SAMPLES_PER_RUN = 5
SAMPLE_MAX_TOKENS = 40
MOST_CHECKS = 32
CHECKPOINTS_KEPT = 2
MAC_SAVES_EVERY_SECONDS = 150
ENDING_SECONDS = 90
MAX_METRICS = 300
GPU_READ_SECONDS = 2.0
GIVE_BACK_SECONDS = 10.0
GPU_READ_TIMEOUT_SECONDS = 5
LOWEST = "lowest_validation_loss"
ALL_STEPS, NO_PROGRESS, OUT_OF_TIME = "all", "patience", "time"
MODEL_FILES = ("*.json", "*.jinja", "*.safetensors", "*.txt", "*.model")
AS_GIVEN = {"dataset_kwargs": {"skip_prepare_dataset": True}, "remove_unused_columns": False}
APPLE_USE = re.compile(r'"Device Utilization %"=(\d+)')


def fetch(spec: dict, report: Report) -> str:
    """The exact version of the model the studio checked, from the local cache when it is there."""
    from huggingface_hub import snapshot_download

    report.send(
        "log", line=f"{spec['model']} at {spec['revision'][:8]}, {spec['download_gb']} GB the first time"
    )
    return snapshot_download(spec["model"], revision=spec["revision"], allow_patterns=list(MODEL_FILES))


def conversation(spec: dict, row: dict) -> dict:
    """Prompt and completion kept apart, so that only the answer is learned."""
    entry = {
        "prompt": [
            {"role": "system", "content": spec["system"]},
            *row.get("history", ()),
            {"role": row.get("speaker", "user"), "content": row["question"]},
        ],
        "completion": [{"role": "assistant", "content": row["answer"]}],
    }
    if spec["thinking_switch"]:
        entry["chat_template_kwargs"] = {"enable_thinking": False}
    return entry


def answers_in(row: dict) -> int:
    """The answers that an example teaches: the last one, and those marked before it."""
    return 1 + len(row.get("learned", ()))


def read_alone(rows: Iterable[dict], most_tokens: int) -> bool:
    """Whether a training groups its examples by their length, and not by their number."""
    return most_tokens > LONG_TOKENS or any(row.get("learned") for row in rows)


def readings(batch: int, most_tokens: int) -> int:
    """How many times the model reads during one step of the usual training. Each time takes a while, however
    short the text."""
    return min(batch, LONG_PIECES) if most_tokens > SHORT_TOKENS else 1


def every_answer_of(spec: dict, row: dict, tokenizer) -> dict:
    entry = conversation(spec, row)
    said = [*entry["prompt"], *entry["completion"]]
    before = len(entry["prompt"]) - 1 - len(row.get("history", ()))

    def render(messages: list[dict], ask: bool) -> list[int]:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=ask, return_dict=True, **entry.get("chat_template_kwargs", {})
        )["input_ids"]

    return turns.encode(said, [*(before + place for place in row.get("learned", ())), len(said) - 1], render)


def refuse_cut(lengths: list[int], *, given: int, most: int) -> None:
    """The library cuts a long text, and silently drops the example when its answer is gone."""
    long = given - len(lengths) + sum(length >= most for length in lengths)
    if long:
        raise RuntimeError(f"{long} of {given} examples are longer than the limit of {most - 1:,} tokens.")


def sample_steps(total: int) -> set[int]:
    return {round(total * part / (SAMPLES_PER_RUN - 1)) for part in range(SAMPLES_PER_RUN)}


class GpuReader:
    """Use and memory of the GPU. The use is read at most every few seconds, because each read costs time."""

    def __init__(self, torch, device: str) -> None:
        self._torch, self._device = torch, device
        self._percent: int | None = None
        self._read_at = self._given_back_at = -math.inf
        if device == "cuda":
            self.total_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9)
        else:
            self.total_gb = round(torch.mps.recommended_max_memory() / 1e9)

    def memory_gb(self) -> float:
        used = (
            self._torch.cuda.memory_reserved()
            if self._device == "cuda"
            else self._torch.mps.driver_allocated_memory()
        )
        return round(used / 1e9, 1)

    def give_back(self) -> float:
        """The memory in use, read before a Mac gets back what PyTorch only holds in reserve. Texts of many
        lengths make that reserve grow by more than 1 GB at each step."""
        held = self.memory_gb()
        if self._device != "cuda" and time.monotonic() - self._given_back_at >= GIVE_BACK_SECONDS:
            self._torch.mps.empty_cache()
            self._given_back_at = time.monotonic()
        return held

    def percent(self) -> int | None:
        if time.monotonic() - self._read_at >= GPU_READ_SECONDS:
            self._read_at = time.monotonic()
            self._percent = self._read()
        return self._percent

    def _read(self) -> int | None:
        command = (
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
            if self._device == "cuda"
            else ["/usr/sbin/ioreg", "-r", "-d", "1", "-c", "IOAccelerator"]
        )
        try:
            text = subprocess.run(
                command, capture_output=True, text=True, timeout=GPU_READ_TIMEOUT_SECONDS, check=True
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        if self._device == "cuda":
            return int(text.split()[0])
        found = APPLE_USE.search(text)
        return int(found[1]) if found else None


def train(spec: dict, out: Path, report: Report) -> dict:
    """Trains on `spec["train"]`, saves the trained weights in `out` and returns the figures of the run."""
    began = time.monotonic()
    settings, rows, validation = spec["settings"], spec["train"], spec["validation"]
    assert 0 < len(rows) <= MAX_EXAMPLES, f"{len(rows)} examples"
    assert 1 <= settings["epochs"] <= MAX_EPOCHS, f"{settings['epochs']} epochs"
    assert 1 <= settings["checks"] <= MOST_CHECKS, f"{settings['checks']} checks"
    method, patience = settings["method"], settings["patience"]
    saves = method != methods.FULL
    assert validation, "a training needs at least one validation example"
    most_tokens = spec["most_tokens"]
    assert most_tokens in (SHORT_TOKENS, LONG_TOKENS, WHOLE_TOKENS), f"{most_tokens} tokens"
    every_answer = read_alone((*rows, *validation), most_tokens)

    report.send("phase", name="Loading the tools")
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, TrainerCallback
    from trl import SFTConfig

    if torch.cuda.is_available():
        device, name = "cuda", torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        device, name = "mps", platform.processor() + " GPU"
    else:
        raise RuntimeError("This machine has no GPU that PyTorch can use")
    bf16 = device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    if device == "cuda" and not bf16:
        raise RuntimeError(f"{name} has no 16-bit brain float support, which this recipe needs")

    report.send("phase", name="Loading the model")
    folder = fetch(spec, report)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = methods.load(method, folder, device=device, bf16=bf16)
    report.send("log", line=f"{name}, {'16' if bf16 else '32'}-bit, PyTorch {torch.__version__}")

    batch, epochs = settings["batch_size"], settings["epochs"]
    at_once = turns.AT_ONCE_TOKENS["modal" if device == "cuda" else "mac"]
    pieces = 1 if every_answer else readings(batch, most_tokens)
    per_epoch = -(-len(rows) // batch)
    total = per_epoch * epochs
    log_every = max(1, total // MAX_METRICS)
    validate_every = max(1, total // settings["checks"] // log_every) * log_every
    sample_at = sample_steps(total)

    def answers() -> list[dict]:
        found = []
        for probe in spec["probes"]:
            asked = {"question": probe} if isinstance(probe, str) else probe
            switch = {"enable_thinking": False} if spec["thinking_switch"] else {}
            inputs = tokenizer.apply_chat_template(
                conversation(spec, {**asked, "answer": ""})["prompt"],
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **switch,
            ).to(device)
            with torch.no_grad():
                made = trainer.model.generate(**inputs, max_new_tokens=SAMPLE_MAX_TOKENS, do_sample=False)
            text = tokenizer.decode(made[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            found.append({"question": asked["question"], "answer": text.strip()})
        return found

    class Live(TrainerCallback):
        """Sends one metric per logged step. Time spent on validation and samples is not training time."""

        def __init__(self) -> None:
            self.gpu = GpuReader(torch, device)
            self.training = 0.0
            self.resumed_at = 0.0
            self.first = 0
            self.checking_since = self.slowest_check = 0.0
            self.lowest, self.without_progress = math.inf, 0
            self.ended = ALL_STEPS
            self.loss = self.validation = 0.0
            self.kept_step, self.kept_loss = 0, math.inf
            self.kept_weights: dict = {}
            self.memory = self.peak_gb = 0.0
            self.sampled: set[int] = set()
            self.waiting: dict | None = None
            self.card_chance = None
            self.saved_at = 0.0

        def pause(self) -> None:
            self.training += time.monotonic() - self.resumed_at

        def resume(self) -> None:
            self.resumed_at = time.monotonic()

        def seconds(self) -> float:
            return self.training + time.monotonic() - self.resumed_at

        def learned(self) -> dict:
            return {name: value for name, value in trainer.model.named_parameters() if value.requires_grad}

        def keep(self, step: int) -> None:
            """Copies what is trained to the computer's memory, in 16 bits when that is everything."""
            kind = torch.bfloat16 if method == methods.FULL else None
            self.kept_step, self.kept_loss = step, self.validation
            self.kept_weights = {
                name: value.detach().to("cpu", dtype=kind, copy=True)
                for name, value in self.learned().items()
            }

        def state(self, step: int) -> dict:
            """What this class must know to go on. The library saves the rest."""
            return {
                "step": step,
                "loss": self.loss,
                "validation": self.validation,
                "lowest": None if self.lowest == math.inf else self.lowest,
                "without_progress": self.without_progress,
                "kept_step": self.kept_step,
                "kept_loss": self.kept_loss if self.kept_weights else None,
                "sampled": sorted(self.sampled),
            }

        def go_on(self, folder: Path, state: dict) -> None:
            from safetensors.torch import load_file

            self.first, self.sampled = state["step"], set(state["sampled"])
            self.loss, self.validation = state["loss"], state["validation"]
            self.lowest = math.inf if state["lowest"] is None else state["lowest"]
            self.without_progress = state["without_progress"]
            if state["kept_loss"] is not None:
                self.kept_step, self.kept_loss = state["kept_step"], state["kept_loss"]
                self.kept_weights = load_file(folder / checkpoints.KEPT_NAME)
            if device == "mps" and (folder / checkpoints.CHANCE_NAME).exists():
                self.card_chance = torch.load(folder / checkpoints.CHANCE_NAME, weights_only=True)

        def held(self) -> None:
            self.memory = self.gpu.give_back()
            self.peak_gb = max(self.peak_gb, self.memory)

        def put_back(self) -> None:
            learned = self.learned()
            assert learned.keys() == self.kept_weights.keys(), (
                "the kept version covers everything that was trained"
            )
            with torch.no_grad():
                for name, value in learned.items():
                    value.copy_(self.kept_weights[name])

        def sample(self, step: int) -> None:
            self.sampled.add(step)
            trainer.model.eval()
            report.send("sample", step=step, items=answers())
            trainer.model.train()

        def on_train_begin(self, args, state, control, **_):
            assert state.max_steps == total, f"{state.max_steps} steps instead of {total}"
            if not self.first:
                self.sample(0)
            report.send("phase", name="Training")
            self.saved_at = time.monotonic()
            self.resume()

        def on_log(self, args, state, control, logs=None, **_):
            if "loss" not in (logs or {}):
                return
            self.loss = float(logs["loss"])
            assert math.isfinite(self.loss), f"the loss is {self.loss} at step {state.global_step}"
            metric = {
                "step": state.global_step,
                "total": total,
                "loss": round(self.loss, 4),
                "tokens_per_second": round(
                    (state.global_step - self.first) * tokens_per_step / self.seconds()
                ),
                "gpu_percent": self.gpu.percent(),
                "memory_gb": self.memory,
                "memory_total_gb": self.gpu.total_gb,
            }
            if control.should_evaluate:
                self.waiting = metric
                self.pause()
                self.checking_since = time.monotonic()
            else:
                report.send("metric", **metric)

        def on_evaluate(self, args, state, control, metrics=None, **_):
            assert self.waiting is not None, "a validation always follows a logged step"
            self.validation = float(metrics["eval_loss"])
            assert math.isfinite(self.validation), f"the validation loss is {self.validation}"
            report.send("metric", **self.waiting, validation_loss=round(self.validation, 4))
            self.waiting = None
            self.slowest_check = max(self.slowest_check, time.monotonic() - self.checking_since)
            better = self.validation < self.lowest
            self.lowest = min(self.lowest, self.validation)
            self.without_progress = 0 if better else self.without_progress + 1
            last = state.global_step == total or control.should_training_stop
            if patience and self.without_progress >= patience and not last:
                self.ended, last = NO_PROGRESS, True
            if better if settings["keep"] == LOWEST else last:
                self.keep(state.global_step)
            if last:
                control.should_training_stop = True
            elif saves:
                control.should_save = True
                return
            self.resume()

        def on_save(self, args, state, control, **_):
            from safetensors.torch import save_file

            folder = Path(args.output_dir) / f"{checkpoints.PREFIX}{state.global_step}"
            if self.kept_weights:
                save_file(self.kept_weights, folder / checkpoints.KEPT_NAME)
            if device == "mps":
                torch.save(torch.mps.get_rng_state(), folder / checkpoints.CHANCE_NAME)
            checkpoints.write(folder, self.state(state.global_step), spec=spec)
            report.saved()
            kept = folder / checkpoints.KEPT_NAME
            report.send(
                "checkpoint",
                step=state.global_step,
                bytes=sum(file.stat().st_size for file in folder.iterdir()),
                kept_bytes=kept.stat().st_size if kept.exists() else 0,
            )
            self.saved_at = time.monotonic()
            self.resume()

        def on_prediction_step(self, args, state, control, **_):
            self.held()

        def on_step_end(self, args, state, control, **_):
            self.held()
            to_end = ENDING_SECONDS + 2 * self.slowest_check
            late = time.monotonic() - began + to_end > spec["most_seconds"]
            if late and state.global_step < total:
                self.ended, control.should_training_stop = OUT_OF_TIME, True
            if late or state.global_step == total:
                control.should_log = control.should_evaluate = True
            waited = time.monotonic() - self.saved_at
            if device == "mps" and saves and not control.should_evaluate and waited > MAC_SAVES_EVERY_SECONDS:
                self.pause()
                self.resume()
                control.should_save = True

        def on_step_begin(self, args, state, control, **_):
            if self.card_chance is not None:
                torch.mps.set_rng_state(self.card_chance)
                self.card_chance = None
            if state.global_step in sample_at and state.global_step > 0:
                self.pause()
                self.sample(state.global_step)
                self.resume()

        def on_train_end(self, args, state, control, **_):
            self.pause()
            self.sample(state.global_step)

    start = spec.get("start")
    if start is not None:
        model = methods.go_on(method, model, Path(start["folder"]), rank=settings["lora_rank"])
        report.send("log", line="Goes on from a trained version")
    left = methods.untouched(method, model)
    if left:
        report.send("log", line=f"Layers left as they are, because they have rows of zeros: {len(left)}")
    live = Live()
    usual = methods.trainer_class(method, learning_rate=settings["learning_rate"], device=device)
    if every_answer:
        learned, followed = (
            [every_answer_of(spec, row, tokenizer) for row in part] for part in (rows, validation)
        )
        turns.refuse_unreadable([*learned, *followed], model.config)
        report.send("log", line=f"Learns {sum(answers_in(row) for row in rows)} answers of the model")
    else:
        learned, followed = ([conversation(spec, row) for row in part] for part in (rows, validation))
    trainer = (turns.with_every_answer(usual) if every_answer else usual)(
        model=model,
        train_dataset=Dataset.from_list(learned),
        eval_dataset=Dataset.from_list(followed),
        **({"data_collator": turns.in_groups(at_once)} if every_answer else {}),
        processing_class=tokenizer,
        peft_config=None
        if start is not None
        else methods.adapter(
            method, rank=settings["lora_rank"], modules=tuple(spec["lora_modules"]), untouched=left
        ),
        callbacks=[live],
        args=SFTConfig(
            output_dir=str(out / checkpoints.FOLDER),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch // pieces,
            gradient_accumulation_steps=pieces,
            per_device_eval_batch_size=batch // pieces,
            learning_rate=settings["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_steps=WARMUP_SHARE,
            max_length=most_tokens,
            logging_steps=log_every,
            logging_nan_inf_filter=False,
            eval_strategy="steps",
            eval_steps=validate_every,
            save_strategy="no",
            save_total_limit=CHECKPOINTS_KEPT,
            bf16=bf16,
            fp16=False,
            dataloader_pin_memory=device == "cuda",
            disable_tqdm=True,
            report_to="none",
            neftune_noise_alpha=settings["noise"] or None,
            seed=settings["seed"],
            **(AS_GIVEN if every_answer else {}),
        ),
    )
    lengths, aside = (
        [len(entry["input_ids"]) for entry in part] for part in (trainer.train_dataset, trainer.eval_dataset)
    )
    whole = (
        [max(row["position_ids"]) + 1 for row in (*learned, *followed)]
        if every_answer
        else [*lengths, *aside]
    )
    refuse_cut(whole, given=len(rows) + len(validation), most=most_tokens)
    tokens_per_step = sum(lengths) / per_epoch
    trained = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    report.send("log", line=f"{len(rows)} examples, {total} steps, {trained / 1e6:.1f} M trained parameters")
    if not saves:
        report.send("log", line="No checkpoint: this method would write the whole model at each check")
    left_off = checkpoints.latest(spec, out.parent) if saves else None
    if left_off is not None:
        live.go_on(*left_off)
        report.send("resumed", step=live.first)
        report.send("log", line=f"Goes on from step {live.first}")
    elif spec["resume"]:
        report.send("log", line="The earlier job left no checkpoint, so this one starts from step 1")
    trainer.train(resume_from_checkpoint=None if left_off is None else str(left_off[0]))

    report.send("phase", name="Saving")
    done = trainer.state.global_step
    assert live.first < done <= total, f"{done} steps done after {live.first}, out of {total}"
    assert 0 < live.kept_step <= done, "every training ends with a validation, so a version was kept"
    if live.ended == NO_PROGRESS:
        report.send("log", line=f"Stopped at step {done}: no progress in the last {patience} checks")
    if live.ended == OUT_OF_TIME:
        report.send("log", line=f"Stopped at step {done}, before the time limit")
    if live.kept_step != done:
        live.put_back()
        if live.kept_step not in live.sampled:
            live.sample(live.kept_step)
    report.send("log", line=f"Kept step {live.kept_step}, with a validation loss of {live.kept_loss:.4f}")
    methods.save(method, trainer.model, out, original=folder)
    here = done - live.first
    speed = len(rows) / per_epoch * here / live.training
    report.send("log", line=f"Trained in {live.training:.0f} s, {speed:.1f} examples per second")
    return {
        "loss": round(live.loss, 4),
        "validation_loss": round(live.kept_loss, 4),
        "last_validation_loss": round(live.validation, 4),
        "kept_step": live.kept_step,
        "steps": done,
        "planned_steps": total,
        "ended": live.ended,
        "resumed_from": live.first,
        "seconds_per_step": round(live.training / here, 4),
        "examples_per_second": round(speed, 2),
        "training_seconds": round(live.training, 1),
        "tokens_per_step": round(tokens_per_step),
        "readings_per_step": round(trainer.readings / here, 2) if every_answer else pieces,
        "peak_memory_gb": live.peak_gb,
        "trained_parameters": trained,
        "files": list(methods.files(method)),
    }
