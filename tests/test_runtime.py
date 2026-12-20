from __future__ import annotations

from pathlib import Path

import pytest
import torch

from llmlab import runtime
from llmlab.runtime import DeviceUnavailable, cache_dir, fingerprint, repo_root, resolve_device
from tests.conftest import REPO_ROOT


def test_cpu_resolves():
    assert resolve_device("cpu") == torch.device("cpu")


def test_unknown_device_is_refused():
    with pytest.raises(DeviceUnavailable, match="not in"):
        resolve_device("tpu")


def test_unavailable_mps_raises_instead_of_falling_back_to_cpu(monkeypatch):
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailable, match="refusing CPU fallback"):
        resolve_device("mps")


def test_unavailable_cuda_raises_instead_of_falling_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceUnavailable, match="refusing CPU fallback"):
        resolve_device("cuda")


def test_mps_with_silent_op_fallback_enabled_is_refused(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(DeviceUnavailable, match="silently run on CPU"):
        resolve_device("mps")


def test_cache_dir_honours_the_override(isolated_cache):
    assert cache_dir() == isolated_cache
    assert isolated_cache.is_dir()


def test_repo_root_is_found_from_a_nested_path():
    assert repo_root(REPO_ROOT / "src" / "llmlab" / "models") == REPO_ROOT


def test_repo_root_outside_a_repository_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        repo_root(tmp_path)


def test_fingerprint_changes_with_content_and_with_name(tmp_path: Path):
    first, second = tmp_path / "a.py", tmp_path / "b.py"
    first.write_text("x = 1\n")
    second.write_text("x = 1\n")
    base = fingerprint([first], tmp_path)
    assert base == fingerprint([first], tmp_path)
    assert base != fingerprint([second], tmp_path)
    first.write_text("x = 2\n")
    assert base != fingerprint([first], tmp_path)


def test_synchronize_and_memory_release_are_safe_no_ops_on_cpu():
    device = torch.device("cpu")
    runtime.synchronize(device)
    runtime.release_accelerator_memory(device)
    assert runtime.accelerator_allocated_bytes(device) is None
