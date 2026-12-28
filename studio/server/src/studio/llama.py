"""Runs a GGUF with llama.cpp's own server, on this Mac, and asks it questions."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from studio import model_file
from studio.asked import PERSON
from studio.errors import StepFailed, StudioError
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
MARK_OPTION = "--alias"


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


def mark_of(home: Path) -> str:
    """The name that the studio of this folder gives to the models it opens itself, readable by `ps`."""
    return f"studio-{hashlib.sha256(str(home.resolve()).encode()).hexdigest()[:16]}"


def commands() -> dict[int, str]:
    """Every process of this Mac, with its command."""
    listed = subprocess.run(
        ["ps", "-axww", "-o", "pid=,command="], capture_output=True, text=True, check=True, timeout=5
    )
    pairs = (line.split(maxsplit=1) for line in listed.stdout.splitlines())
    return {int(pair[0]): pair[1] for pair in pairs if len(pair) == 2}


def mark_in(command: str) -> str:
    """The mark that a model was opened with, or nothing."""
    pairs = itertools.pairwise(command.split())
    return next((value for option, value in pairs if option == MARK_OPTION), "")


def _marked(mark: str) -> list[int]:
    return [pid for pid, command in commands().items() if mark_in(command) == mark]


def end_all(find: Callable[[], list[int]]) -> int:
    """Ends the models that `find` returns, and makes sure of it. Returns how many there were."""
    left = find()
    for number in (signal.SIGTERM, signal.SIGKILL):
        for pid in find():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, number)
        deadline = time.monotonic() + STOP_SECONDS
        while find() and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
    still = find()
    if still:
        raise StudioError(f"A model is still in memory after {2 * STOP_SECONDS} s (process {still[0]})")
    return len(left)


def end_left(home: Path) -> int:
    """Ends the models that a closed or killed studio of this folder left in memory. Returns how many."""
    mark = mark_of(home)
    return end_all(lambda: _marked(mark))


class LlamaServer:
    """One model in memory. macOS ends the process after `life_seconds`, even if the studio has crashed.
    `mark` names the studio that opened it, when no job of its own does. `ended` says that an answer is
    complete although the model writes on, so that no time goes into words that nobody reads."""

    _ended: Callable[[str], bool] | None = None

    def __init__(
        self,
        server: str,
        model: Path,
        *,
        life_seconds: int,
        log: Path,
        mark: str = "",
        talks: int = PARALLEL,
        context: int = CONTEXT_TOKENS,
        ended: Callable[[str], bool] | None = None,
    ) -> None:
        self.model, self._url, self._ended = model, "", ended
        port = _free_port()
        bounded = ["/usr/bin/perl", "-e", "alarm shift @ARGV; exec @ARGV", str(life_seconds)]
        command = [server, "-m", str(model), "--host", "127.0.0.1", "--port", str(port)]
        command += ["-ngl", "99", "-c", str(context), "-np", str(talks), "--jinja", "--no-webui"]
        command += [MARK_OPTION, mark] if mark else []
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

    def write(
        self, messages: list[dict], opening: str, sampling: dict, go_on: Callable[[str], bool]
    ) -> tuple[str, bool]:
        """Writes after `opening`, piece by piece, for as long as `go_on` accepts the text so far. Closing the
        connection ends the writing in llama.cpp too. The second value says that the model ended by itself."""
        prompt = self._prompt(messages, thinking=False) + opening
        text, stopped_by = self._stream({**sampling, "prompt": prompt}, go_on)
        return text, stopped_by not in ("", "limit")

    def _stream(self, body: dict, go_on: Callable[[str], bool]) -> tuple[str, str]:
        """The text, and what ended it in the words of llama.cpp, or nothing when `go_on` did."""
        request = urllib.request.Request(
            f"{self._url}/completion",
            json.dumps({**body, "stream": True}).encode(),
            {"Content-Type": "application/json"},
        )
        text = ""
        with urllib.request.urlopen(request, timeout=ANSWER_SECONDS) as reply:
            for line in reply:
                if not line.startswith(b"data: "):
                    continue
                piece = json.loads(line[len(b"data: ") :])
                if "error" in piece:
                    raise StepFailed(f"llama.cpp stopped writing: {str(piece['error'])[:300]}")
                text += piece["content"]
                if not go_on(text):
                    return text, ""
                if piece["stop"]:
                    return text, piece["stop_type"]
        raise StepFailed("llama.cpp ended a message before its last word")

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
        told = {}
        if variant["thinking_tokens"]:
            limit = {"n_predict": variant["thinking_tokens"], "stop": [THINKING_END]}
            thought = self._post("/completion", {**body, **limit, "prompt": prompt})
            told["thought_cut"] = thought["stop_type"] == "limit"
            prompt += thought["content"] + THINKING_END + variant["after_thinking"]
        grammar = {"grammar": variant["grammar"]} if variant["grammar"] else {}
        wanted = {**body, **grammar, "prompt": prompt, "n_predict": sampling["max_tokens"]}
        if (ended := self._ended) is not None:
            text, stopped_by = self._stream(wanted, lambda text: not ended(text))
            return {"answer": text.strip(), "finished": stopped_by != "limit", **told}
        reply = self._post("/completion", wanted)
        return {"answer": reply["content"].strip(), "finished": reply["stop_type"] != "limit", **told}
