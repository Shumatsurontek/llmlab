from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

TINY_TABLE = {
    "experiment": "core-unit-test",
    "kind": "train",
    "tier": 0,
    "device": "cpu",
    "tokenizer": "byte",
    "model": {
        "vocab_size": 256,
        "context_length": 16,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "mlp_ratio": 4,
        "dropout": 0.0,
        "linear_bias": False,
        "tie_embeddings": True,
    },
    "data": {
        "name": "unit-test-corpus",
        "source": "url",
        "url": "file:///nonexistent",
        "sha256": "0" * 64,
        "max_bytes": 1_000_000,
        "download_timeout_seconds": 5.0,
        "val_fraction": 0.2,
    },
    "train": {
        "batch_size": 8,
        "learning_rate": 0.003,
        "min_lr_ratio": 0.1,
        "warmup_steps": 2,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "grad_clip_norm": 1.0,
        "max_steps": 20,
        "max_tokens": 2560,
        "max_wall_seconds": 60.0,
        "eval_every_steps": 10,
        "eval_regions": 16,
        "eval_region_tokens": 16,
        "seed": 7,
    },
}


@pytest.fixture
def tiny_table() -> dict:
    return copy.deepcopy(TINY_TABLE)


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cache = tmp_path / "cache"
    monkeypatch.setenv("LLMLAB_CACHE", str(cache))
    return cache


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "corpus.txt"
    path.write_bytes(b"the quick brown fox jumps over the lazy dog. " * 400)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def toml_dump(table: dict) -> str:
    def scalar(value: object) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, str):
            return f'"{value}"'
        return repr(value)

    def inline(mapping: dict) -> str:
        return "{ " + ", ".join(f'"{key}" = {scalar(value)}' for key, value in mapping.items()) + " }"

    variants = [
        f'[[variant]]\nname = "{variant["name"]}"\nset = {inline(variant["set"])}'
        for variant in table.get("variant", [])
    ]
    top = [f"{key} = {scalar(value)}" for key, value in table.items() if not isinstance(value, dict | list)]
    sections = [
        "\n".join([f"[{key}]", *(f"{name} = {scalar(item)}" for name, item in value.items())])
        for key, value in table.items()
        if isinstance(value, dict)
    ]
    return "\n".join(top) + "\n\n" + "\n\n".join([*sections, *variants]) + "\n"
