"""Text datasets held as one file: checksum-pinned into the shared cache, then split and batched."""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import typing
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from llmlab.config import DataConfig, HubDataConfig
from llmlab.data import DatasetError
from llmlab.runtime import cache_dir
from llmlab.tokenizers import bpe as bpe_module
from llmlab.tokenizers.bpe import apply_merges, train_bpe

ALLOWED_SCHEMES = ("https", "file")
DOWNLOAD_CHUNK_BYTES = 1 << 16
LOCK_WAIT_MAX_SECONDS = 600.0
LOCK_POLL_SECONDS = 0.5
BPE_CODE_ID_CHARS = 12
HUB_WORKER = (sys.executable, "-m", "llmlab.data.hub")
HUB_WORKER_ENVIRONMENT = {"HF_HUB_DISABLE_TELEMETRY": "1"}
HUB_WORKER_STDERR_TAIL_CHARS = 2000


__all__ = ["DatasetError"]


def _download(cfg: DataConfig, destination: Path) -> None:
    max_chunks = cfg.max_bytes // DOWNLOAD_CHUNK_BYTES + 2
    digest = hashlib.sha256()
    received = 0
    with (
        urllib.request.urlopen(cfg.url, timeout=cfg.download_timeout_seconds) as response,
        destination.open("wb") as out,
    ):
        for _ in range(max_chunks):
            chunk = response.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            received += len(chunk)
            if received > cfg.max_bytes:
                raise DatasetError(f"{cfg.name}: download exceeds data.max_bytes {cfg.max_bytes}")
            digest.update(chunk)
            out.write(chunk)
        else:
            raise DatasetError(f"{cfg.name}: download did not finish within {max_chunks} chunks")
    if digest.hexdigest() != cfg.sha256:
        raise DatasetError(f"{cfg.name}: sha256 mismatch, expected {cfg.sha256}, got {digest.hexdigest()}")


def _lock_bounded(lock_fd: int, name: str) -> None:
    for _ in range(math.ceil(LOCK_WAIT_MAX_SECONDS / LOCK_POLL_SECONDS) + 1):
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(LOCK_POLL_SECONDS)
        else:
            return
    raise DatasetError(
        f"{name}: dataset lock timeout after {LOCK_WAIT_MAX_SECONDS:.0f}s, "
        "another session is downloading it; report blocked"
    )


def _sha256_of(path: Path, bytes_max: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for _ in range(bytes_max // DOWNLOAD_CHUNK_BYTES + 2):
            chunk = handle.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                return digest.hexdigest(), size
            digest.update(chunk)
            size += len(chunk)
            if size > bytes_max:
                break
    raise DatasetError(f"{path}: holds more than its bound of {bytes_max} bytes")


def _materialize_from_hub(cfg: HubDataConfig, destination: Path) -> None:
    command = [*HUB_WORKER, json.dumps(dataclasses.asdict(cfg)), str(destination)]
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=cfg.download_timeout_seconds,
            check=False,
            env=os.environ | HUB_WORKER_ENVIRONMENT,
        )
    except subprocess.TimeoutExpired as error:
        raise DatasetError(
            f"{cfg.name}: not materialised from the hub within data.download_timeout_seconds "
            f"{cfg.download_timeout_seconds:.0f}s; report blocked"
        ) from error
    if done.returncode != 0:
        raise DatasetError(
            f"{cfg.name}: hub worker exited {done.returncode}: {done.stderr[-HUB_WORKER_STDERR_TAIL_CHARS:]}"
        )
    obtained, size = _sha256_of(destination, cfg.take_bytes)
    if obtained != cfg.sha256:
        raise DatasetError(
            f"{cfg.name}: sha256 mismatch over {size} bytes, expected {cfg.sha256}, got {obtained}"
        )


def fetch(cfg: DataConfig | HubDataConfig) -> Path:
    if isinstance(cfg, HubDataConfig):
        return _fetch_into_cache(cfg, cfg.take_bytes, _materialize_from_hub)
    scheme = urlparse(cfg.url).scheme
    if scheme not in ALLOWED_SCHEMES:
        raise DatasetError(f"{cfg.name}: url scheme {scheme!r} not in {ALLOWED_SCHEMES}")
    return _fetch_into_cache(cfg, cfg.max_bytes, _download)


def _fetch_into_cache(
    cfg: DataConfig | HubDataConfig, bytes_max: int, produce: Callable[[typing.Any, Path], None]
) -> Path:
    directory = cache_dir() / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / cfg.sha256
    lock_fd = os.open(directory / f"{cfg.sha256}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        _lock_bounded(lock_fd, cfg.name)
        if final.is_file():
            size = final.stat().st_size
            if size > bytes_max:
                raise DatasetError(f"{cfg.name}: cached file holds {size} bytes, above its bound {bytes_max}")
            return final
        partial = directory / f"{cfg.sha256}.partial"
        try:
            produce(cfg, partial)
            os.replace(partial, final)
        finally:
            partial.unlink(missing_ok=True)
        return final
    finally:
        os.close(lock_fd)


def load_splits(path: Path, val_fraction: float) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).long()
    boundary = int(tokens.numel() * (1.0 - val_fraction))
    return tokens[:boundary], tokens[boundary:]


def split_bytes(path: Path, val_fraction: float) -> tuple[bytes, bytes]:
    raw = path.read_bytes()
    boundary = int(len(raw) * (1.0 - val_fraction))
    return raw[:boundary], raw[boundary:]


def bpe_code_id() -> str:
    """Short hash of the BPE implementation, so a changed trainer never reads an older tokenization."""
    return hashlib.sha256(Path(bpe_module.__file__).read_bytes()).hexdigest()[:BPE_CODE_ID_CHARS]


def load_bpe_splits(
    path: Path, sha256: str, val_fraction: float, vocab_size: int
) -> tuple[torch.Tensor, torch.Tensor, float]:
    train_bytes, val_bytes = split_bytes(path, val_fraction)
    directory = cache_dir() / "tokenized"
    directory.mkdir(parents=True, exist_ok=True)
    cached = directory / f"{sha256}-bpe{vocab_size}-val{val_fraction}-code{bpe_code_id()}.npz"
    if not cached.is_file():
        merges, train_ids = train_bpe(train_bytes, vocab_size)
        partial = directory / f"{cached.name}.{os.getpid()}.partial.npz"
        np.savez(partial, merges=merges, train=train_ids, val=apply_merges(val_bytes, merges))
        os.replace(partial, cached)
    with np.load(cached) as stored:
        train_ids, val_ids = stored["train"], stored["val"]
    bytes_per_token = len(val_bytes) / val_ids.size
    return torch.from_numpy(train_ids).long(), torch.from_numpy(val_ids).long(), bytes_per_token


def _windows(
    tokens: torch.Tensor, offsets: torch.Tensor, context_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    index = offsets.unsqueeze(1) + torch.arange(context_length).unsqueeze(0)
    return tokens[index], tokens[index + 1]


def sample_batch(
    tokens: torch.Tensor,
    batch_size: int,
    context_length: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert tokens.numel() > context_length + 1, "split shorter than one training window"
    offsets = torch.randint(0, tokens.numel() - context_length - 1, (batch_size,), generator=generator)
    inputs, targets = _windows(tokens, offsets, context_length)
    return inputs.to(device), targets.to(device)


def region_batches(
    tokens: torch.Tensor, regions: int, region_tokens: int, context_length: int, batch_size: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Windows that tile `regions` evenly spaced spans of `region_tokens` tokens.

    Where the spans sit depends only on the split, `regions` and `region_tokens`. Models with different
    context lengths cut the same spans into different windows, so they are scored on the same tokens.
    """
    assert region_tokens % context_length == 0, "a region must hold a whole number of windows"
    assert tokens.numel() > region_tokens + 1, "split shorter than one evaluation region"
    last = tokens.numel() - region_tokens - 1
    starts = torch.linspace(0, last, regions).long()
    within = torch.arange(0, region_tokens, context_length)
    offsets = (starts.unsqueeze(1) + within.unsqueeze(0)).reshape(-1)
    return [_windows(tokens, chunk, context_length) for chunk in offsets.split(batch_size)]


def fixed_batches(
    tokens: torch.Tensor, batches: int, batch_size: int, context_length: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    assert tokens.numel() > context_length + 1, "split shorter than one evaluation window"
    last = tokens.numel() - context_length - 1
    offsets = torch.linspace(0, last, batches * batch_size).long()
    return [_windows(tokens, chunk, context_length) for chunk in offsets.split(batch_size)]
