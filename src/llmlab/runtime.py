"""Device resolution, shared cache location, seeding and code fingerprinting."""

from __future__ import annotations

import gc
import hashlib
import os
import random
from pathlib import Path

import torch

CACHE_ENV = "LLMLAB_CACHE"
MPS_FALLBACK_ENV = "PYTORCH_ENABLE_MPS_FALLBACK"
SUPPORTED_DEVICES = ("cpu", "mps", "cuda")


class DeviceUnavailable(RuntimeError):
    pass


def resolve_device(name: str) -> torch.device:
    if name not in SUPPORTED_DEVICES:
        raise DeviceUnavailable(f"device {name!r} not in {SUPPORTED_DEVICES}")
    if name == "mps":
        if os.environ.get(MPS_FALLBACK_ENV, "0") not in ("", "0"):
            raise DeviceUnavailable(
                f"{MPS_FALLBACK_ENV} is set: ops would silently run on CPU; unset it and report blocked"
            )
        if not torch.backends.mps.is_available():
            raise DeviceUnavailable("device 'mps' requested but not available; refusing CPU fallback")
    if name == "cuda" and not torch.cuda.is_available():
        raise DeviceUnavailable("device 'cuda' requested but not available; refusing CPU fallback")
    return torch.device(name)


def release_accelerator_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def synchronize(device: torch.device) -> None:
    """Wait for queued accelerator work, so that a clock read after it covers what was submitted."""
    if device.type == "mps":
        torch.mps.synchronize()
    if device.type == "cuda":
        torch.cuda.synchronize()


def accelerator_allocated_bytes(device: torch.device) -> int | None:
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return None


def cache_dir() -> Path:
    override = os.environ.get(CACHE_ENV)
    path = Path(override) if override else Path.home() / ".cache" / "llmlab"
    path.mkdir(parents=True, exist_ok=True)
    return path


def repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "src" / "llmlab").is_dir():
            return candidate
    raise FileNotFoundError(f"no llmlab repository root above {start}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def fingerprint(paths: list[Path], relative_to: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(relative_to)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
