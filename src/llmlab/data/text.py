"""Single-file text datasets: checksum-pinned download into the shared cache, split, batching."""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from llmlab.config import DataConfig
from llmlab.runtime import cache_dir
from llmlab.tokenizers import bpe as bpe_module
from llmlab.tokenizers.bpe import apply_merges, train_bpe

ALLOWED_SCHEMES = ("https", "file")
DOWNLOAD_CHUNK_BYTES = 1 << 16
LOCK_WAIT_MAX_SECONDS = 600.0
LOCK_POLL_SECONDS = 0.5
BPE_CODE_ID_CHARS = 12


class DatasetError(RuntimeError):
    pass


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


def fetch(cfg: DataConfig) -> Path:
    scheme = urlparse(cfg.url).scheme
    if scheme not in ALLOWED_SCHEMES:
        raise DatasetError(f"{cfg.name}: url scheme {scheme!r} not in {ALLOWED_SCHEMES}")
    directory = cache_dir() / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / cfg.sha256
    lock_fd = os.open(directory / f"{cfg.sha256}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        _lock_bounded(lock_fd, cfg.name)
        if final.is_file():
            size = final.stat().st_size
            if size > cfg.max_bytes:
                raise DatasetError(
                    f"{cfg.name}: cached file holds {size} bytes, above max_bytes {cfg.max_bytes}"
                )
            return final
        partial = directory / f"{cfg.sha256}.partial"
        try:
            _download(cfg, partial)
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


def fixed_batches(
    tokens: torch.Tensor, batches: int, batch_size: int, context_length: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    assert tokens.numel() > context_length + 1, "split shorter than one evaluation window"
    last = tokens.numel() - context_length - 1
    offsets = torch.linspace(0, last, batches * batch_size).long()
    return [_windows(tokens, chunk, context_length) for chunk in offsets.split(batch_size)]
