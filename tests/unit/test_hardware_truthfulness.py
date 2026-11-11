"""Available backends must return real results and truthful execution metadata."""

import hashlib
from unittest.mock import Mock

from dubchain.hardware.base import AccelerationResult
from dubchain.hardware.cpu import CPUAccelerator, CPUConfig
from dubchain.hardware.opencl import (
    OpenCLAccelerator,
    OpenCLConfig,
    OpenCLMemoryManager,
)
from dubchain.hardware.manager import HardwareManager
from dubchain.hardware.detection import AccelerationType
from dubchain.crypto.signatures import PrivateKey


def test_opencl_cpu_crypto_fallback_uses_real_digests_and_signatures():
    accelerator = OpenCLAccelerator(OpenCLConfig())
    payloads = [b"", b"abc", b"x" * 123]
    result = accelerator.execute_operation("hash_batch", {"data": payloads})
    assert result.success
    assert result.acceleration_type == AccelerationType.CPU
    assert result.data == [hashlib.sha256(value).digest() for value in payloads]
    key = PrivateKey.generate()
    signature = key.sign(b"original").to_bytes()
    public = key.get_public_key().to_bytes()
    assert accelerator.verify_signatures_batch(
        [signature], [b"original"], [public]
    ) == [True]
    assert accelerator.verify_signatures_batch([signature], [b"changed"], [public]) == [
        False
    ]
    assert accelerator.verify_signatures_batch([signature], [b"original"]) == [False]
    assert not accelerator.execute_operation("invented", {}).success
    assert not CPUAccelerator(CPUConfig()).execute_operation("invented", {}).success


def test_benchmark_rejects_incorrect_output_instead_of_reporting_speed():
    manager = HardwareManager()
    bad = Mock()
    bad.is_available.return_value = True
    bad.execute_operation.return_value = AccelerationResult(
        True, 0.001, 1000000, data=[b"not-sha256"]
    )
    manager.register_accelerator("incorrect", bad)
    manager._initialized = True
    result = manager.benchmark_accelerators([b"abc"], iterations=1)
    assert not result["incorrect"]["success"]
    assert result["incorrect"]["throughput"] == 0


def test_memory_accounting_tracks_allocations_not_device_capacity(monkeypatch):
    import dubchain.hardware.opencl as module

    monkeypatch.setattr(module, "OPENCL_AVAILABLE", True)
    device = Mock()
    device.get_info.return_value = 1024 * 1024
    buffer = Mock()
    monkeypatch.setattr(module.cl, "Buffer", Mock(return_value=buffer))
    memory = OpenCLMemoryManager(Mock(), device)
    assert memory.get_memory_usage() == 0
    allocation = memory.allocate(1024)
    assert memory.get_memory_usage() == 1024 / (1024 * 1024)
    memory.deallocate(allocation)
    buffer.release.assert_called_once()
    assert memory.get_memory_usage() == 0
