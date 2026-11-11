"""Regression coverage for crypto backends, CPU fallback and archive restores."""

import hashlib
import io
import tarfile

import numpy as np
import pytest

from dubchain.crypto.gpu_crypto import GPUCrypto
from dubchain.crypto.optimized_crypto import OptimizedCrypto
from dubchain.crypto.optimized_gpu_crypto import OptimizedGPUCrypto
from dubchain.crypto.signatures import PrivateKey
from dubchain.cuda.cuda_config import CUDAConfig
from dubchain.cuda.cuda_manager import CUDAManager
from dubchain.cuda.cuda_utils import get_cuda_memory_info
from dubchain.consensus.cuda_consensus import CUDAConsensusAccelerator
from dubchain.hardware.cpu import CPUAccelerator, CPUConfig, CPUBatchProcessor
from dubchain.hardware.detection import SIMDType
from dubchain.performance.optimizations import OptimizationManager
from dubchain.storage.backup import (
    BackupConfig,
    BackupInfo,
    BackupManager,
    BackupStatus,
    BackupType,
    CompressionType,
)


@pytest.mark.parametrize("algorithm", ["sha256", "sha3_256", "blake2b"])
def test_cpu_and_gpu_entry_points_return_real_digests(algorithm):
    data = [b"", b"abc", b"abc\x00", bytes(range(256))]
    expected = [hashlib.new(algorithm, item).digest() for item in data]
    gpu = GPUCrypto()
    optimized = OptimizedGPUCrypto()
    assert gpu.hash_data_batch_gpu(data, algorithm) == expected
    assert optimized.hash_data_batch_optimized(data, algorithm) == expected
    for backend in ("torch", "cupy"):
        assert getattr(gpu, f"_hash_batch_{backend}")(data, algorithm) == expected
        assert (
            getattr(optimized, f"_hash_batch_{backend}_optimized")(data, algorithm)
            == expected
        )


def test_accelerator_signature_checks_reject_forgeries():
    key = PrivateKey.generate()
    message = b"authorized transaction"
    public = key.get_public_key().to_bytes()
    signature = key.sign(message).to_bytes()
    entries = [
        (message, signature, public, "secp256k1"),
        (b"tampered", signature, public, "secp256k1"),
        (message, b"\x01" * 64, public, "secp256k1"),
        (message, signature, public, "unknown"),
    ]
    expected = [True, False, False, False]
    gpu = GPUCrypto()
    optimized = OptimizedGPUCrypto()
    assert gpu.verify_signatures_gpu(entries) == expected
    assert optimized.verify_signatures_batch_optimized(entries) == expected
    for backend in ("torch", "cupy"):
        assert getattr(gpu, f"_verify_signatures_{backend}")(entries) == expected
        assert (
            getattr(optimized, f"_verify_signatures_{backend}_optimized")(entries)
            == expected
        )
    consensus = CUDAConsensusAccelerator()
    assert consensus.verify_signatures_batch(
        [signature, signature], [public, public], [message, b"tampered"]
    ) == [True, False]


def test_optimized_crypto_uses_matching_keys_and_real_verification():
    crypto = OptimizedCrypto(OptimizationManager())
    try:
        private, public = crypto.generate_keypair()
        key = PrivateKey.from_bytes(private)
        assert key.get_public_key().to_bytes() == public
        message = b"signed payload"
        signature = key.sign(message).to_bytes()
        assert crypto.verify_signature(message, signature, public)
        assert not crypto.verify_signature(b"tampered", signature, public)
        assert not crypto._optimized_ecdsa_verify(message, b"\x01" * 64, public)
    finally:
        crypto.executor.shutdown()


def test_cpu_batch_fallback_receives_chunks_and_preserves_cardinality():
    manager = CUDAManager(CUDAConfig(enable_cuda=False, chunk_size=2))
    chunks = []

    def transform(batch):
        chunks.append(batch)
        return [value * 2 for value in batch]

    assert manager.batch_operation(transform, [1, 2, 3, 4, 5]) == [2, 4, 6, 8, 10]
    assert chunks == [[1, 2], [3, 4], [5]]


@pytest.mark.timeout(2)
def test_cuda_memory_info_does_not_deadlock_on_cpu():
    assert isinstance(get_cuda_memory_info(), dict)


@pytest.mark.parametrize(
    "simd", [SIMDType.AVX512, SIMDType.AVX2, SIMDType.AVX, SIMDType.SSE4]
)
def test_simd_preserves_every_batch_item(simd):
    processor = CPUBatchProcessor(CPUConfig(enable_thread_pool=False))
    processor.simd_type = simd
    assert processor.process_batch([b"\x01\x02", b"\x03"]) == [b"\x03\x05", b"\x07"]


def test_cpu_execute_operation_returns_valid_result():
    cpu = CPUAccelerator(CPUConfig(enable_thread_pool=False))
    result = cpu.execute_operation("matrix_multiply", {"a": [[2, 3]], "b": [[4], [5]]})
    assert result.success
    np.testing.assert_array_equal(result.data, [[23]])
    result = cpu.execute_operation("hash_batch", {"data": [b"abc"]})
    assert result.success
    assert result.data == [hashlib.sha256(b"abc").digest()]
    assert not cpu.execute_operation(
        "matrix_multiply", {"a": [[1, 2]], "b": [[1]]}
    ).success


def test_tar_restore_uses_requested_destination(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "data.txt").write_text("original")
    manager = BackupManager(
        BackupConfig(
            backup_dir=str(tmp_path / "backups"), compression=CompressionType.TAR_GZ
        )
    )
    backup_id = manager.create_backup(str(source))
    assert backup_id is not None
    target = tmp_path / "renamed"
    assert manager.restore_backup(backup_id, str(target))
    assert (target / "data.txt").read_text() == "original"


@pytest.mark.parametrize(
    "name,kind",
    [("../escaped", "file"), ("/escaped", "file"), ("source/link", "symlink")],
)
def test_tar_restore_rejects_unsafe_members_before_writing(tmp_path, name, kind):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo(name)
        if kind == "symlink":
            member.type = tarfile.SYMTYPE
            member.linkname = "../../escaped"
            tar.addfile(member)
        else:
            member.size = 3
            tar.addfile(member, io.BytesIO(b"bad"))
    manager = BackupManager(BackupConfig(backup_dir=str(tmp_path / "backups")))
    info = BackupInfo(
        "bad",
        BackupType.FULL,
        "source",
        str(archive),
        0,
        0,
        BackupStatus.COMPLETED,
        CompressionType.TAR_GZ,
    )
    assert not manager._perform_restore(info, str(tmp_path / "target"))
    assert not (tmp_path / "target").exists()
    assert not (tmp_path / "escaped").exists()


def test_failed_benchmark_is_not_reported_as_fast_success():
    from dubchain.performance.benchmarks import BenchmarkConfig, Microbenchmark

    benchmark = Microbenchmark(
        BenchmarkConfig(
            warmup_iterations=0,
            min_iterations=1,
            max_iterations=1,
            max_duration=0,
        )
    )

    def failing_operation():
        raise ValueError("cannot execute")

    with pytest.raises(RuntimeError, match="failed on iteration"):
        benchmark.benchmark_function(failing_operation, "failing")


@pytest.mark.timeout(2)
def test_logging_shutdown_wakes_workers_without_waiting_for_interval():
    from dubchain.logging.aggregation import DistributedAggregator, LogAggregator

    aggregator = LogAggregator(flush_interval=3600)
    distributed = DistributedAggregator("node", [aggregator], sync_interval=3600)
    distributed.shutdown()
    assert not distributed._sync_thread.is_alive()
    assert not aggregator._flush_thread.is_alive()


@pytest.mark.parametrize("algorithm", ["secp256k1", "ed25519"])
def test_optimized_signing_round_trip(algorithm):
    crypto = OptimizedCrypto(OptimizationManager())
    try:
        private, public = crypto.generate_keypair(algorithm)
        signature = crypto.sign_data(b"payload", private, algorithm)
        assert len(signature) == 64
        assert crypto.verify_signature(b"payload", signature, public, algorithm)
        assert not crypto.verify_signature(b"tampered", signature, public, algorithm)
    finally:
        crypto.executor.shutdown()


@pytest.mark.parametrize("enabled", [False, True])
def test_signature_batch_rejects_missing_keys_and_invalid_members(enabled):
    manager = OptimizationManager()
    if enabled:
        manager.enable_optimization("batching_signature_aggregation")
    crypto = OptimizedCrypto(manager)
    try:
        pairs = [crypto.generate_keypair() for _ in range(2)]
        message = hashlib.sha256(b"payload").digest()
        signatures = [crypto.sign_data(message, private) for private, _ in pairs]
        public = [key for _, key in pairs]
        assert crypto.aggregate_signatures(
            signatures, public, message
        ).verification_result
        assert not crypto.aggregate_signatures(
            signatures, public[:1], message
        ).verification_result
        assert not crypto.aggregate_signatures(
            signatures, public, bytes(32)
        ).verification_result
        assert not crypto.aggregate_signatures([], [], message).verification_result
    finally:
        crypto.executor.shutdown()


@pytest.mark.asyncio
async def test_sync_signature_batch_preserves_mixed_algorithm_order_in_event_loop():
    crypto = OptimizedCrypto(OptimizationManager())
    try:
        entries = []
        expected = []
        for index in range(12):
            algorithm = "secp256k1" if index % 2 else "ed25519"
            private, public = crypto.generate_keypair(algorithm)
            signature = crypto.sign_data(b"payload", private, algorithm)
            valid = index % 3 == 0
            entries.append(
                (b"payload" if valid else b"tampered", signature, public, algorithm)
            )
            expected.append(valid)
        assert crypto.verify_signatures_batch(entries) == expected
    finally:
        crypto.executor.shutdown()
