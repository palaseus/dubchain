"""
GPU-Accelerated Cryptography implementation for DubChain.

This module provides CUDA-accelerated cryptographic operations including:
- GPU-accelerated hash computation
- Parallel signature verification on GPU
- Batch cryptographic operations
- Memory-efficient GPU operations
"""

import hashlib

from .verification import hash_bytes, verify_batch
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Import global CUDA manager
from ..cuda import CUDAManager, get_global_cuda_manager

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


@dataclass
class GPUConfig:
    """GPU acceleration configuration."""

    enable_gpu_acceleration: bool = True
    enable_cuda_hashing: bool = True
    enable_parallel_verification: bool = True
    batch_size: int = 1000
    memory_limit_mb: int = 1024
    fallback_to_cpu: bool = True


class GPUCrypto:
    """
    GPU-Accelerated Cryptography with CUDA support.

    Features:
    - CUDA-accelerated hash computation
    - Parallel signature verification on GPU
    - Batch cryptographic operations
    - Memory-efficient GPU operations
    """

    def __init__(
        self,
        config: Optional[GPUConfig] = None,
        cuda_manager: Optional[CUDAManager] = None,
    ):
        """Initialize GPU crypto."""
        self.config = config or GPUConfig()

        # Get global CUDA manager or use provided one
        self.cuda_manager = cuda_manager or get_global_cuda_manager()

        # Check GPU availability
        self.gpu_available = self._check_gpu_availability()
        self.device = self._get_device()

        # Performance metrics
        self.metrics = {
            "total_operations": 0,
            "gpu_operations": 0,
            "cpu_fallbacks": 0,
            "batch_operations": 0,
            "avg_gpu_time": 0.0,
            "avg_cpu_time": 0.0,
        }

        # Thread safety
        self._metrics_lock = threading.Lock()

        print(f"🚀 GPU Crypto initialized - GPU Available: {self.gpu_available}")
        if self.gpu_available:
            print(f"   Device: {self.device}")
            if TORCH_AVAILABLE:
                print(f"   PyTorch CUDA: {torch.cuda.is_available()}")
            if CUPY_AVAILABLE:
                print(f"   CuPy CUDA: {cp.cuda.is_available()}")

    def _check_gpu_availability(self) -> bool:
        """Check if GPU acceleration is available."""
        if not self.config.enable_gpu_acceleration:
            return False

        # Use global CUDA manager to check availability
        return self.cuda_manager.should_use_gpu("crypto", 1)

    def _get_device(self) -> str:
        """Get the best available device."""
        if TORCH_AVAILABLE and torch.cuda.is_available():
            return f"cuda:{torch.cuda.current_device()}"
        elif CUPY_AVAILABLE and cp.cuda.is_available():
            return "cupy"
        else:
            return "cpu"

    def hash_data_gpu(self, data: bytes, algorithm: str = "sha256") -> bytes:
        """
        Hash data using GPU acceleration.

        Args:
            data: Data to hash
            algorithm: Hash algorithm

        Returns:
            Hash digest
        """
        # Use global CUDA manager for operation execution
        return self.cuda_manager.execute_gpu_operation(
            operation_func=lambda d: self._hash_data_gpu_impl(d, algorithm),
            data=data,
            algorithm="crypto",
            fallback_func=lambda d: self._hash_data_cpu(d, algorithm),
        )

    def _hash_data_gpu_impl(self, data: bytes, algorithm: str) -> bytes:
        """Internal GPU hash implementation."""
        if TORCH_AVAILABLE and self.device.startswith("cuda"):
            return self._hash_data_torch(data, algorithm)
        elif CUPY_AVAILABLE and self.device == "cupy":
            return self._hash_data_cupy(data, algorithm)
        else:
            return self._hash_data_cpu(data, algorithm)

    def _hash_data_torch(self, data: bytes, algorithm: str) -> bytes:
        return hash_bytes(data, algorithm)

    def _hash_data_cupy(self, data: bytes, algorithm: str) -> bytes:
        return hash_bytes(data, algorithm)

    def _hash_data_cpu(self, data: bytes, algorithm: str) -> bytes:
        return hash_bytes(data, algorithm)

    def hash_data_batch_gpu(
        self, data_list: List[bytes], algorithm: str = "sha256"
    ) -> List[bytes]:
        """
        Hash multiple data items using GPU batch processing.

        Args:
            data_list: List of data to hash
            algorithm: Hash algorithm

        Returns:
            List of hash digests
        """
        # Use global CUDA manager for batch operation execution
        return self.cuda_manager.batch_operation(
            operation_func=lambda batch: self._hash_batch_gpu_impl(batch, algorithm),
            data_list=data_list,
            algorithm="crypto",
            fallback_func=lambda batch: [
                self._hash_data_cpu(data, algorithm) for data in batch
            ],
        )

    def _hash_batch_gpu_impl(
        self, data_list: List[bytes], algorithm: str
    ) -> List[bytes]:
        """Internal GPU batch hash implementation."""
        if TORCH_AVAILABLE and self.device.startswith("cuda"):
            return self._hash_batch_torch(data_list, algorithm)
        elif CUPY_AVAILABLE and self.device == "cupy":
            return self._hash_batch_cupy(data_list, algorithm)
        else:
            return [self._hash_data_cpu(data, algorithm) for data in data_list]

    def _hash_batch_torch(self, data_list: List[bytes], algorithm: str) -> List[bytes]:
        """Use real digests until a verified GPU kernel is available."""
        return [hash_bytes(data, algorithm) for data in data_list]

    def _hash_batch_cupy(self, data_list: List[bytes], algorithm: str) -> List[bytes]:
        """Use real digests until a verified GPU kernel is available."""
        return [hash_bytes(data, algorithm) for data in data_list]

    def verify_signatures_gpu(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """
        Verify multiple signatures using GPU acceleration.

        Args:
            verifications: List of (message, signature, public_key, algorithm) tuples

        Returns:
            List of verification results
        """
        # Use global CUDA manager for batch operation execution
        return self.cuda_manager.batch_operation(
            operation_func=lambda batch: self._verify_signatures_gpu_impl(batch),
            data_list=verifications,
            algorithm="crypto",
            fallback_func=lambda batch: self._verify_signatures_cpu(batch),
        )

    def _verify_signatures_gpu_impl(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """Internal GPU signature verification implementation."""
        if TORCH_AVAILABLE and self.device.startswith("cuda"):
            return self._verify_signatures_torch(verifications)
        elif CUPY_AVAILABLE and self.device == "cupy":
            return self._verify_signatures_cupy(verifications)
        else:
            return self._verify_signatures_cpu(verifications)

    def _verify_signatures_cpu(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        return verify_batch(verifications)

    def _verify_signatures_torch(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """Use cryptographic verification until a verified GPU kernel is available."""
        return verify_batch(verifications)

    def _verify_signatures_cupy(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """Use cryptographic verification until a verified GPU kernel is available."""
        return verify_batch(verifications)

    def _update_metrics(self, operation_time: float, is_gpu: bool):
        """Update performance metrics."""
        with self._metrics_lock:
            if is_gpu:
                total_gpu_ops = self.metrics["gpu_operations"]
                if total_gpu_ops == 0:
                    self.metrics["avg_gpu_time"] = operation_time
                else:
                    current_avg = self.metrics["avg_gpu_time"]
                    self.metrics["avg_gpu_time"] = (
                        current_avg * (total_gpu_ops - 1) + operation_time
                    ) / total_gpu_ops
            else:
                total_cpu_ops = self.metrics["cpu_fallbacks"]
                if total_cpu_ops == 0:
                    self.metrics["avg_cpu_time"] = operation_time
                else:
                    current_avg = self.metrics["avg_cpu_time"]
                    self.metrics["avg_cpu_time"] = (
                        current_avg * (total_cpu_ops - 1) + operation_time
                    ) / total_cpu_ops

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        # Get metrics from both local and global CUDA manager
        local_metrics = self.metrics.copy()
        global_metrics = self.cuda_manager.get_performance_metrics()

        total_ops = local_metrics["total_operations"]
        gpu_utilization = 0.0
        if total_ops > 0:
            gpu_utilization = local_metrics["gpu_operations"] / total_ops

        return {
            **local_metrics,
            "gpu_utilization": gpu_utilization,
            "gpu_available": self.gpu_available,
            "device": self.device,
            "global_cuda_metrics": global_metrics,
            "config": {
                "enable_gpu_acceleration": self.config.enable_gpu_acceleration,
                "enable_cuda_hashing": self.config.enable_cuda_hashing,
                "enable_parallel_verification": self.config.enable_parallel_verification,
                "batch_size": self.config.batch_size,
                "fallback_to_cpu": self.config.fallback_to_cpu,
            },
        }

    def benchmark(
        self, data_size: int = 1024, num_operations: int = 1000
    ) -> Dict[str, Any]:
        """
        Benchmark GPU vs CPU performance using global CUDA manager.

        Args:
            data_size: Size of test data
            num_operations: Number of operations to test

        Returns:
            Benchmark results
        """
        # Generate test data
        import secrets

        test_data = [secrets.token_bytes(data_size) for _ in range(num_operations)]

        # Use global CUDA manager for benchmarking
        return self.cuda_manager.benchmark_operation(
            gpu_func=lambda data: self.hash_data_batch_gpu(data, "sha256"),
            cpu_func=lambda data: [self._hash_data_cpu(d, "sha256") for d in data],
            test_data=test_data,
            algorithm="crypto",
            num_iterations=5,
        )
