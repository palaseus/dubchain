"""
CPU SIMD hardware acceleration for DubChain.

This module provides CPU SIMD optimizations including:
- AVX-512 vectorization for x86 processors
- ARM NEON SIMD for ARM processors
- Multi-core parallel processing
- Performance optimization
"""

import time

from ..crypto.verification import hash_bytes, verify_signature_bytes
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

from .base import (
    HardwareAccelerator,
    AccelerationResult,
    AccelerationConfig,
    AccelerationStatus,
    PerformanceMetrics,
    BatchProcessor,
    MemoryManager,
    ErrorHandler,
)
from .detection import AccelerationType, SIMDType


@dataclass
class CPUConfig(AccelerationConfig):
    """CPU-specific configuration."""
    
    max_threads: int = 0  # 0 = auto-detect
    enable_avx512: bool = True
    enable_avx2: bool = True
    enable_avx: bool = True
    enable_sse4: bool = True
    enable_neon: bool = True
    chunk_size: int = 1000
    enable_thread_pool: bool = True
    thread_pool_size: int = 0  # 0 = auto-detect


class CPUMemoryManager(MemoryManager):
    """CPU memory manager with SIMD optimizations."""
    
    def __init__(self, config: CPUConfig):
        """Initialize CPU memory manager."""
        self.config = config
        self.allocated_arrays: Dict[int, np.ndarray] = {}
        self.array_counter = 0
        
    def allocate(self, size_bytes: int) -> int:
        """Allocate CPU memory array."""
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy not available")
        
        try:
            # Allocate aligned memory for SIMD operations
            array = np.empty(size_bytes // 4, dtype=np.float32)
            array_id = self.array_counter
            self.allocated_arrays[array_id] = array
            self.array_counter += 1
            return array_id
        except Exception as e:
            ErrorHandler.handle_error(e, "CPU memory allocation")
            raise
    
    def deallocate(self, array_id: int) -> None:
        """Deallocate CPU memory array."""
        if array_id in self.allocated_arrays:
            del self.allocated_arrays[array_id]
    
    def get_memory_usage(self) -> float:
        """Get CPU memory usage in MB."""
        if not PSUTIL_AVAILABLE:
            return 0.0
        
        try:
            process = psutil.Process()
            return process.memory_info().rss / (1024 * 1024)
        except Exception:
            return 0.0
    
    def get_available_memory(self) -> float:
        """Get available CPU memory in MB."""
        if not PSUTIL_AVAILABLE:
            return 0.0
        
        try:
            return psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            return 0.0


class CPUBatchProcessor(BatchProcessor):
    """CPU batch processor with SIMD optimizations."""
    
    def __init__(self, config: CPUConfig):
        """Initialize CPU batch processor."""
        self.config = config
        self.simd_type = self._detect_simd_type()
        self.thread_pool: Optional[ThreadPoolExecutor] = None
        self._init_thread_pool()
        
    def _detect_simd_type(self) -> SIMDType:
        """Detect available SIMD type."""
        if not NUMPY_AVAILABLE:
            return SIMDType.NONE
        
        try:
            # NumPy selects the supported instructions for each operation.
            # Report the portable path rather than guessing from printed build info.
            return SIMDType.NONE

        except Exception:
            return SIMDType.NONE
    
    def _init_thread_pool(self) -> None:
        """Initialize thread pool for parallel processing."""
        if not self.config.enable_thread_pool:
            return
        
        try:
            max_threads = self.config.max_threads
            if max_threads == 0:
                max_threads = psutil.cpu_count(logical=True) if PSUTIL_AVAILABLE else 4
            
            self.thread_pool = ThreadPoolExecutor(max_workers=max_threads)
        except Exception as e:
            ErrorHandler.handle_error(e, "Thread pool initialization")
    
    def process_batch(self, data: List[bytes]) -> List[bytes]:
        """Process batch of data using CPU SIMD."""
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy not available")
        
        try:
            if not data:
                return []
            
            # Convert bytes to numpy arrays
            arrays = []
            for item in data:
                if isinstance(item, bytes):
                    array = np.frombuffer(item, dtype=np.uint8).astype(np.float32)
                    arrays.append(array)
            
            if not arrays:
                return []
            
            # Process based on SIMD type
            if self.simd_type == SIMDType.AVX512:
                results = self._process_avx512(arrays)
            elif self.simd_type == SIMDType.AVX2:
                results = self._process_avx2(arrays)
            elif self.simd_type == SIMDType.AVX:
                results = self._process_avx(arrays)
            elif self.simd_type == SIMDType.SSE4:
                results = self._process_sse4(arrays)
            elif self.simd_type == SIMDType.NEON:
                results = self._process_neon(arrays)
            else:
                results = self._process_scalar(arrays)
            
            # Convert back to bytes
            byte_results = []
            for result in results:
                byte_data = result.astype(np.uint8).tobytes()
                byte_results.append(byte_data)
            
            return byte_results
            
        except Exception as e:
            ErrorHandler.handle_error(e, "CPU batch processing")
            raise
    
    def _process_avx512(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        """Use NumPy's CPU dispatch for each array, retaining batch boundaries."""
        return [array * 2.0 + 1.0 for array in arrays]

    def _process_avx2(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        return self._process_avx512(arrays)

    def _process_avx(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        return self._process_avx512(arrays)

    def _process_sse4(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        return self._process_avx512(arrays)

    def _process_neon(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        """Process using ARM NEON SIMD."""
        # NEON can process 4 floats at once
        return self._process_sse4(arrays)
    
    def _process_scalar(self, arrays: List[np.ndarray]) -> List[np.ndarray]:
        """Process using scalar operations."""
        results = []
        for array in arrays:
            # Simple scalar processing
            result = array * 2.0 + 1.0
            results.append(result)
        
        return results
    
    def get_optimal_batch_size(self) -> int:
        """Get optimal batch size for CPU."""
        if not PSUTIL_AVAILABLE:
            return self.config.batch_size
        
        try:
            # Get CPU count
            cpu_count = psutil.cpu_count(logical=True)
            
            # Estimate based on CPU cores and SIMD capabilities
            if self.simd_type == SIMDType.AVX512:
                return cpu_count * 1000
            elif self.simd_type == SIMDType.AVX2:
                return cpu_count * 800
            elif self.simd_type == SIMDType.AVX:
                return cpu_count * 600
            elif self.simd_type == SIMDType.SSE4:
                return cpu_count * 400
            elif self.simd_type == SIMDType.NEON:
                return cpu_count * 400
            else:
                return cpu_count * 200
                
        except Exception:
            return self.config.batch_size
    
    def cleanup(self) -> None:
        """Cleanup thread pool."""
        if self.thread_pool:
            self.thread_pool.shutdown(wait=True)


class CPUAccelerator(HardwareAccelerator):
    """CPU hardware accelerator with SIMD optimizations."""
    
    def __init__(self, config: CPUConfig):
        """Initialize CPU accelerator."""
        super().__init__(config)
        self.cpu_config = config
        self.memory_manager: Optional[CPUMemoryManager] = None
        self.batch_processor: Optional[CPUBatchProcessor] = None
        self.cpu_info: Optional[Dict[str, Any]] = None
        
    def initialize(self) -> bool:
        """Initialize CPU accelerator."""
        if not NUMPY_AVAILABLE:
            self.status = AccelerationStatus.UNAVAILABLE
            return False
        
        try:
            # Initialize memory manager
            self.memory_manager = CPUMemoryManager(self.cpu_config)
            
            # Initialize batch processor
            self.batch_processor = CPUBatchProcessor(self.cpu_config)
            
            # Get CPU info
            self.cpu_info = self._get_cpu_info()
            
            self.status = AccelerationStatus.AVAILABLE
            return True
            
        except Exception as e:
            ErrorHandler.handle_error(e, "CPU initialization")
            self.status = AccelerationStatus.ERROR
            return False
    
    def cleanup(self) -> None:
        """Cleanup CPU resources."""
        try:
            if self.memory_manager:
                # Clear all allocated arrays
                for array_id in list(self.memory_manager.allocated_arrays.keys()):
                    self.memory_manager.deallocate(array_id)
            
            if self.batch_processor:
                self.batch_processor.cleanup()
                
        except Exception as e:
            ErrorHandler.handle_error(e, "CPU cleanup")
    
    def is_available(self) -> bool:
        """Check if CPU acceleration is available."""
        return NUMPY_AVAILABLE  # CPU should always be available if NumPy is available
    
    def get_acceleration_type(self) -> AccelerationType:
        """Get acceleration type."""
        if self.batch_processor:
            simd_type = self.batch_processor.simd_type
            if simd_type == SIMDType.AVX512:
                return AccelerationType.AVX512
            elif simd_type == SIMDType.AVX2:
                return AccelerationType.AVX2
            elif simd_type == SIMDType.AVX:
                return AccelerationType.AVX
            elif simd_type == SIMDType.SSE4:
                return AccelerationType.SSE4
            elif simd_type == SIMDType.NEON:
                return AccelerationType.NEON
        
        return AccelerationType.CPU
    
    def execute_operation(self, operation: str, data: Dict[str, Any]) -> 'AccelerationResult':
        """Execute an operation with given data."""
        
        start_time = time.time()
        
        try:
            if operation == "matrix_multiply":
                # Simple matrix multiplication example
                a = data.get("a")
                b = data.get("b")
                if a is not None and b is not None:
                    result = np.dot(a, b)
                else:
                    raise ValueError('Both matrices are required')
            elif operation == "hash_batch":
                # Hash batch operation
                batch_data = data.get("data", [])
                result = [hash_bytes(item, data.get("algorithm", "sha256")) for item in batch_data]
            elif operation == 'compute_hash':
                result = hash_bytes(data['data'],data.get('algorithm','sha256'))
            else:
                raise ValueError('Unsupported accelerator operation')
            
            execution_time = time.time() - start_time
            throughput = len(data) / execution_time if execution_time > 0 else 0
            
            return AccelerationResult(
                success=True,
                execution_time=execution_time,
                throughput=throughput,
                data=result, acceleration_type=AccelerationType.CPU
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return AccelerationResult(
                success=False,
                execution_time=execution_time,
                throughput=0,
                data=None,
                error_message=str(e), acceleration_type=AccelerationType.CPU
            )
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get CPU device information."""
        if not self.cpu_info:
            return {}
        
        return {
            "type": "CPU",
            "cpu_info": self.cpu_info,
            "simd_type": self.batch_processor.simd_type.value if self.batch_processor else "NONE",
            "memory_usage_mb": self.memory_manager.get_memory_usage() if self.memory_manager else 0.0,
            "available_memory_mb": self.memory_manager.get_available_memory() if self.memory_manager else 0.0,
            "status": self.status.value,
        }
    
    def _get_cpu_info(self) -> Dict[str, Any]:
        """Get CPU information."""
        try:
            import platform
            
            info = {
                "processor": platform.processor(),
                "machine": platform.machine(),
                "platform": platform.platform(),
                "architecture": platform.machine(),
            }
            
            if PSUTIL_AVAILABLE:
                cpu_freq = psutil.cpu_freq()
                info.update({
                    "cores": psutil.cpu_count(logical=False),
                    "cpu_count": psutil.cpu_count(logical=False),
                    "cpu_count_logical": psutil.cpu_count(logical=True),
                    "frequency": cpu_freq.current if cpu_freq else 0.0,
                    "cpu_freq": cpu_freq._asdict() if cpu_freq else {},
                })
            
            # Add SIMD capabilities
            if self.batch_processor:
                info["simd_capabilities"] = [self.batch_processor.simd_type.value]
            else:
                info["simd_capabilities"] = ["NONE"]
            
            return info
            
        except Exception as e:
            ErrorHandler.handle_error(e, "Getting CPU info")
            return {}
    
    def hash_batch(self, data: List[bytes], algorithm: str = "sha256") -> List[bytes]:
        """Hash batch of data using CPU SIMD."""
        if not self.is_available() or not self.batch_processor:
            raise RuntimeError("CPU accelerator not available")
        
        start_time = time.time()
        try:
            results = [hash_bytes(item, algorithm) for item in data]
            duration_ms = (time.time() - start_time) * 1000
            self._record_operation(duration_ms, True)
            return results
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self._record_operation(duration_ms, False)
            ErrorHandler.handle_error(e, "CPU hash batch")
            raise
    
    def verify_signatures_batch(self, signatures: List[bytes], messages: List[bytes], public_keys: Optional[List[bytes]] = None) -> List[bool]:
        """Verify signatures against explicit keys; absent keys cannot authenticate."""
        if len(signatures) != len(messages):
            raise ValueError("Signature and message counts must match")
        if public_keys is None:
            return [False] * len(signatures)
        if len(public_keys) != len(signatures):
            raise ValueError("Public key count must match signature count")
        return [verify_signature_bytes(msg, sig, key)
                for sig, msg, key in zip(signatures, messages, public_keys)]
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get CPU performance statistics."""
        metrics = self.get_metrics()
        device_info = self.get_device_info()
        
        return {
            "metrics": {
                "operations_count": metrics.operations_count,
                "avg_time_ms": metrics.avg_time_ms,
                "throughput_ops_per_sec": metrics.throughput_ops_per_sec,
                "error_count": metrics.error_count,
            },
            "device": device_info,
            "memory": {
                "usage_mb": device_info.get("memory_usage_mb", 0.0),
                "available_mb": device_info.get("available_memory_mb", 0.0),
            },
            "simd": {
                "type": device_info.get("simd_type", "NONE"),
                "optimal_batch_size": self.batch_processor.get_optimal_batch_size() if self.batch_processor else 0,
            },
            "status": self.status.value,
        }
    
    # Test compatibility methods
    def get_cpu_info(self) -> Dict[str, Any]:
        """Get CPU information."""
        return self._get_cpu_info()
    
    def supports_avx(self) -> bool:
        """Check if AVX is supported."""
        if self.batch_processor:
            return self.batch_processor.simd_type in [SIMDType.AVX, SIMDType.AVX2, SIMDType.AVX512]
        return False
    
    def supports_neon(self) -> bool:
        """Check if NEON is supported."""
        if self.batch_processor:
            return self.batch_processor.simd_type == SIMDType.NEON
        return False
    
    def matrix_multiply(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Perform matrix multiplication."""
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy not available")
        
        try:
            return np.dot(a, b)
        except Exception as e:
            self.error_handler.handle_error(e)
            raise
    
    def compute_hash(self, data: bytes) -> bytes:
        """Compute hash of data."""
        import hashlib
        return hashlib.sha256(data).digest()
    
    def vector_add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Perform vector addition."""
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy not available")
        
        try:
            return a + b
        except Exception as e:
            self.error_handler.handle_error(e)
            raise
