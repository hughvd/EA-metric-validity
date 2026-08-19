import sys
from types import SimpleNamespace

import pytest

from ea_probe_validity.gpu_preflight import inspect_cuda_allocation


class _FakeCuda:
    def __init__(self, used_bytes, *, failure_index=None):
        self.used_bytes = list(used_bytes)
        self.failure_index = failure_index

    def device_count(self):
        return len(self.used_bytes)

    def set_device(self, index):
        if index == self.failure_index:
            raise RuntimeError("device busy")

    def mem_get_info(self, index):
        total = 40 * 1024**3
        return total - self.used_bytes[index], total

    def synchronize(self, index):
        del index

    def get_device_name(self, index):
        return f"fixture-gpu-{index}"


def _install_fake_torch(monkeypatch, cuda):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=cuda, empty=lambda *_args, **_kwargs: object()),
    )


def test_cuda_preflight_accepts_clean_allocation(monkeypatch):
    _install_fake_torch(monkeypatch, _FakeCuda([256 * 1024**2] * 4))
    result = inspect_cuda_allocation(minimum_devices=2)
    assert result["status"] == "ready"
    assert result["device_count"] == 4


def test_cuda_preflight_rejects_contaminated_allocation(monkeypatch):
    _install_fake_torch(monkeypatch, _FakeCuda([0, 4 * 1024**3]))
    with pytest.raises(RuntimeError, match="already used"):
        inspect_cuda_allocation(minimum_devices=2)


def test_cuda_preflight_rejects_unavailable_device(monkeypatch):
    _install_fake_torch(monkeypatch, _FakeCuda([0, 0], failure_index=1))
    with pytest.raises(RuntimeError, match="busy, unhealthy, or outside"):
        inspect_cuda_allocation(minimum_devices=2)
