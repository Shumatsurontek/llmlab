"""Merges the trained weights into their model and converts the result to a GGUF that llama.cpp runs."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from studio_gpu import methods
from studio_gpu.report import Report
from studio_gpu.train import fetch

CONVERTER_TAG = "b13721"
CONVERTER_COMMIT = "9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe"
CONVERTER_SOURCE = "https://github.com/ggml-org/llama.cpp"
CONVERTER_FOLDERS = ("conversion", "gguf-py")
GGUF_TYPE = "q8_0"
GIT_SECONDS = 180
CONVERT_SECONDS = 600
FREE_GB = 8
ERROR_CHARS = 500


def _run(command: list[str], *, seconds: int, what: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True, timeout=seconds, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{what} failed: {(done.stderr or done.stdout).strip()[-ERROR_CHARS:]}")
    return done.stdout


def converter(tools: Path, report: Report) -> Path:
    """The converter of one fixed version of llama.cpp, fetched once and checked by its commit."""
    folder = tools / f"llama.cpp-{CONVERTER_TAG}"
    if not folder.is_dir():
        report.send("log", line=f"Fetching the converter of llama.cpp {CONVERTER_TAG}")
        draft = tools / f"draft-{os.getpid()}"
        draft.parent.mkdir(parents=True, exist_ok=True)
        clone = ["git", "clone", "--quiet", "--depth", "1", "--branch", CONVERTER_TAG]
        clone += ["--filter=blob:none", "--sparse", CONVERTER_SOURCE, str(draft)]
        _run(clone, seconds=GIT_SECONDS, what="Fetching llama.cpp")
        sparse = ["git", "-C", str(draft), "sparse-checkout", "set", *CONVERTER_FOLDERS]
        _run(sparse, seconds=GIT_SECONDS, what="Fetching the converter")
        draft.rename(folder)
    commit = _run(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], seconds=GIT_SECONDS, what="Checking llama.cpp"
    )
    if commit.strip() != CONVERTER_COMMIT:
        raise RuntimeError(f"{folder} is not llama.cpp {CONVERTER_TAG}")
    return folder / "convert_hf_to_gguf.py"


def convert(script: Path, model: str | Path, target: Path) -> None:
    partial = target.with_suffix(".partial")
    command = [sys.executable, str(script), str(model), "--outfile", str(partial), "--outtype", GGUF_TYPE]
    _run(command, seconds=CONVERT_SECONDS, what="The conversion to GGUF")
    partial.replace(target)


def _room(folder: Path) -> None:
    free = shutil.disk_usage(folder).free / 1e9
    if free < FREE_GB:
        raise RuntimeError(f"The Mac has {free:.0f} GB free. The conversion needs {FREE_GB} GB.")


def original(spec: dict, out: Path, report: Report) -> dict:
    """The same conversion of the original weights alone, for a model that nobody trained here yet."""
    report.send("phase", name="Loading the tools")
    _room(out)
    script = converter(Path(spec["tools"]), report)
    folder = fetch(spec, report)
    report.send("phase", name="Converting the original model, once")
    target = Path(spec["base_gguf"])
    target.parent.mkdir(parents=True, exist_ok=True)
    convert(script, folder, target)
    return {"base_gguf": str(target), "bytes": target.stat().st_size}


def export(spec: dict, out: Path, report: Report) -> dict:
    """Writes `model.gguf` in `out`, and once per model the same conversion of the original weights."""
    report.send("phase", name="Loading the tools")
    _room(out)
    from transformers import AutoTokenizer

    script = converter(Path(spec["tools"]), report)
    folder = fetch(spec, report)

    report.send("phase", name="Merging the weights")
    merged = methods.merged(spec["method"], original=folder, trained=spec["adapter"])
    draft = out / "merged"
    methods.write_as_published(merged, draft, original=folder)
    AutoTokenizer.from_pretrained(folder).save_pretrained(draft)
    del merged

    report.send("phase", name="Converting to GGUF")
    target = out / "model.gguf"
    convert(script, draft, target)
    shutil.rmtree(draft)

    original = Path(spec["base_gguf"])
    if not original.is_file():
        report.send("phase", name="Converting the original model, once")
        original.parent.mkdir(parents=True, exist_ok=True)
        convert(script, folder, original)
    return {"file": target.name, "bytes": target.stat().st_size, "base_gguf": str(original)}
