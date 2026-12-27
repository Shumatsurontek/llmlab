"""Runs a GGUF with llama.cpp's own server, on this Mac, and asks it questions."""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from studio import model_file
from studio.asked import PERSON
from studio.errors import StepFailed
from studio.limits import ANSWER_SECONDS, MODEL_START_SECONDS

SERVER_VARIABLE = "STUDIO_LLAMA_SERVER"
LM_STUDIO = Path.home() / ".lmstudio" / "extensions" / "backends"
LM_STUDIO_BUILD = re.compile(r"^llama\.cpp-mac-arm64-apple-metal-advsimd-(\d+)\.(\d+)\.(\d+)$")
CONTEXT_TOKENS = 32768
PARALLEL = 4
SEED = 1
PICK_TOKENS = 5
LETTER = {"tokens": 2, "temperature": 0, "thinking": False}
THINKING_END = "</think>"
POLL_SECONDS = 0.1
STOP_SECONDS = 5


def binary() -> str:
    chosen = os.environ.get(SERVER_VARIABLE) or shutil.which("llama-server")
    if chosen:
        return chosen
    builds = []
    for folder in LM_STUDIO.iterdir() if LM_STUDIO.is_dir() else ():
        version = LM_STUDIO_BUILD.match(folder.name)
        if version and (folder / "llama-server").is_file():
            builds.append((tuple(map(int, version.groups())), str(folder / "llama-server")))
    if not builds:
        raise StepFailed("llama-server was not found. Install it with: brew install llama.cpp")
    return max(builds)[1]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class LlamaServer:
    """One model in memory. macOS ends the process after `life_seconds`, even if the studio has crashed."""

    def __init__(self, server: str, model: Path, *, life_seconds: int, log: Path) -> None:
        self.model, self._url = model, ""
        port = _free_port()
        bounded = ["/usr/bin/perl", "-e", "alarm shift @ARGV; exec @ARGV", str(life_seconds)]
        command = [server, "-m", str(model), "--host", "127.0.0.1", "--port", str(port)]
        command += ["-ngl", "99", "-c", str(CONTEXT_TOKENS), "-np", str(PARALLEL), "--jinja", "--no-webui"]
        own = model_file.own_template(model)
        if own is not None:
            template = log.with_name(f"{log.stem}-template.jinja")
            template.write_text(own, encoding="utf-8")
            command += ["--chat-template-file", str(template)]
        with log.open("ab") as output:
            self._process = subprocess.Popen(
                [*bounded, *command], stdin=subprocess.DEVNULL, stdout=output, stderr=output
            )
        self._url = f"http://127.0.0.1:{port}"
        self._wait(log)

    def _wait(self, log: Path) -> None:
        deadline = time.monotonic() + MODEL_START_SECONDS
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"{self._url}/health", timeout=2) as reply:
                    if reply.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(POLL_SECONDS)
        self.close()
        last = log.read_text(errors="replace").strip().splitlines()[-1:]
        raise StepFailed(f"llama.cpp could not load {self.model.name}: {' '.join(last)[:300]}")

    def running(self) -> bool:
        return self._process.poll() is None

    def close(self) -> None:
        if self.running():
            self._process.terminate()
            try:
                self._process.wait(timeout=STOP_SECONDS)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=STOP_SECONDS)

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(
            f"{self._url}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=ANSWER_SECONDS) as reply:
            return json.load(reply)

    def _prompt(self, messages: list[dict], *, thinking: bool) -> str:
        switch = {"enable_thinking": thinking}
        return self._post("/apply-template", {"messages": messages, "chat_template_kwargs": switch})["prompt"]

    def warm_up(self) -> None:
        """The first answer also compiles the GPU programs. It must not count in anyone's speed."""
        self._post("/completion", {"prompt": "Hello", "n_predict": 1})

    def pick(
        self, question: str, grammar: str, tokens: int = PICK_TOKENS, shown: tuple[tuple[str, str], ...] = ()
    ) -> str:
        """The most likely of the few short answers that the grammar allows, after solved questions."""
        messages = [
            {"role": role, "content": text}
            for pair in shown
            for role, text in zip(("user", "assistant"), pair, strict=True)
        ]
        prompt = self._prompt([*messages, {"role": "user", "content": question}], thinking=False)
        body = {"prompt": prompt, "n_predict": tokens, "temperature": 0, "grammar": grammar}
        return self._post("/completion", body)["content"].strip()

    def choose(self, question: str, letters: str, shown: tuple[tuple[str, str], ...] = ()) -> str:
        return self.pick(question, f"root ::= [{letters}]", LETTER["tokens"], shown)[0]

    def ask(self, variant: dict, question: dict, sampling: dict) -> dict:
        """`variant` comes from `measure.variant`, `question` holds a prompt and the messages before it."""
        messages = [{"role": "system", "content": variant["system"]}] if variant["system"] else []
        for shown, answer in variant["examples"]:
            messages += [{"role": "user", "content": shown}, {"role": "assistant", "content": answer}]
        last = {"role": question.get("speaker", PERSON), "content": question["prompt"]}
        messages += [*question["history"], last]
        body = {
            "temperature": sampling["temperature"],
            "top_k": sampling["top_k"],
            "top_p": 1.0,
            "min_p": 0.0,
            "repeat_penalty": sampling["repetition_penalty"],
            "seed": sampling.get("seed", SEED),
        }
        prompt = self._prompt(messages, thinking=variant["thinking_tokens"] > 0)
        if variant["thinking_tokens"]:
            limit = {"n_predict": variant["thinking_tokens"], "stop": [THINKING_END]}
            thought = self._post("/completion", {**body, **limit, "prompt": prompt})
            prompt += thought["content"] + THINKING_END + variant["after_thinking"]
        grammar = {"grammar": variant["grammar"]} if variant["grammar"] else {}
        reply = self._post(
            "/completion", {**body, **grammar, "prompt": prompt, "n_predict": sampling["max_tokens"]}
        )
        return {"answer": reply["content"].strip(), "finished": reply["stop_type"] != "limit"}
