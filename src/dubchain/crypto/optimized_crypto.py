"""
Optimized Cryptography implementation for DubChain.

This module provides performance optimizations for cryptographic operations including:
- Parallel signature verification
- Hardware acceleration support
- Result caching with TTL
- Vectorized operations
- Batch processing
"""

import asyncio
import hashlib

from .verification import hash_bytes, verify_signature_bytes
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import secp256k1

    SECP256K1_AVAILABLE = True
except ImportError:
    SECP256K1_AVAILABLE = False

try:
    import cryptography.hazmat.primitives.asymmetric.ed25519 as ed25519
    import cryptography.hazmat.primitives.hashes as hashes
    from cryptography.hazmat.primitives import serialization

    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from ..performance.optimizations import OptimizationFallback, OptimizationManager


@dataclass
class VerificationCache:
    """Cached verification result with TTL."""

    result: bool
    timestamp: float = field(default_factory=time.time)
    ttl: float = 300.0  # 5 minutes default TTL


@dataclass
class AggregatedSignature:
    """Aggregated signature data."""

    signatures: List[bytes]
    public_keys: List[bytes]
    message_hash: bytes
    aggregated_signature: Optional[bytes] = None
    verification_result: Optional[bool] = None


@dataclass
class CryptoConfig:
    """Cryptography optimization configuration."""

    enable_parallel_verification: bool = True
    enable_hardware_acceleration: bool = True
    enable_result_caching: bool = True
    enable_vectorized_operations: bool = True
    cache_ttl: float = 300.0  # seconds
    max_parallel_workers: int = 4
    batch_size: int = 100


class OptimizedCrypto:
    """
    Optimized Cryptography with performance enhancements.

    Features:
    - Parallel signature verification
    - Hardware acceleration
    - Result caching with TTL
    - Vectorized operations
    - Batch processing
    """

    def __init__(
        self,
        optimization_manager: OptimizationManager,
        config: Optional[CryptoConfig] = None,
    ):
        """Initialize optimized crypto."""
        self.optimization_manager = optimization_manager
        self.config = config or CryptoConfig()

        # Verification cache
        self.verification_cache: Dict[str, VerificationCache] = {}
        self.cache_lock = threading.RLock()

        # Parallel execution
        self.executor = ThreadPoolExecutor(max_workers=self.config.max_parallel_workers)

        # Hardware acceleration
        self.hardware_acceleration_available = self._check_hardware_acceleration()

        # Performance metrics
        self.metrics = {
            "total_verifications": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "parallel_verifications": 0,
            "hardware_accelerated": 0,
            "vectorized_operations": 0,
            "avg_verification_time": 0.0,
        }

        # Thread safety
        self._metrics_lock = threading.Lock()

    def _check_hardware_acceleration(self) -> bool:
        """Check if hardware acceleration is available."""
        if not SECP256K1_AVAILABLE:
            return False

        try:
            # Test hardware acceleration
            test_key = secp256k1.PrivateKey()
            test_msg = b"test message"
            test_sig = test_key.ecdsa_sign(test_msg)
            return True
        except Exception:
            return False

    @OptimizationFallback
    def verify_signature(
        self,
        message: bytes,
        signature: bytes,
        public_key: bytes,
        algorithm: str = "secp256k1",
    ) -> bool:
        """
        Verify signature with optimizations.

        Args:
            message: Message to verify
            signature: Signature to verify
            public_key: Public key
            algorithm: Signature algorithm

        Returns:
            True if signature is valid
        """
        if not self.optimization_manager.is_optimization_enabled(
            "crypto_parallel_verification"
        ):
            return self._verify_signature_baseline(
                message, signature, public_key, algorithm
            )

        start_time = time.time()
        self.metrics["total_verifications"] += 1

        # Create cache key
        cache_key = self._create_cache_key(message, signature, public_key, algorithm)

        # Check cache first
        if self.config.enable_result_caching:
            with self.cache_lock:
                if cache_key in self.verification_cache:
                    cache_entry = self.verification_cache[cache_key]
                    if time.time() - cache_entry.timestamp < cache_entry.ttl:
                        self.metrics["cache_hits"] += 1
                        return cache_entry.result
                    else:
                        # Expired cache entry
                        del self.verification_cache[cache_key]

        self.metrics["cache_misses"] += 1

        # Perform verification
        result = self._verify_signature_optimized(
            message, signature, public_key, algorithm
        )

        # Cache result
        if self.config.enable_result_caching:
            with self.cache_lock:
                self.verification_cache[cache_key] = VerificationCache(
                    result=result, ttl=self.config.cache_ttl
                )

        # Update metrics
        verification_time = time.time() - start_time
        self._update_verification_metrics(verification_time)

        return result

    def _verify_signature_baseline(
        self, message: bytes, signature: bytes, public_key: bytes, algorithm: str
    ) -> bool:
        self.metrics["total_verifications"] += 1
        return verify_signature_bytes(message, signature, public_key, algorithm)

    def _verify_signature_optimized(
        self, message: bytes, signature: bytes, public_key: bytes, algorithm: str
    ) -> bool:
        return verify_signature_bytes(message, signature, public_key, algorithm)

    def _optimized_ecdsa_verify(
        self, message: bytes, signature: bytes, public_key: bytes
    ) -> bool:
        return verify_signature_bytes(message, signature, public_key)

    def _basic_ecdsa_verify(
        self, message: bytes, signature: bytes, public_key: bytes
    ) -> bool:
        return verify_signature_bytes(message, signature, public_key)

    def _verify_single_signature(
        self, signature: bytes, public_key: bytes, message_hash: bytes
    ) -> bool:
        return verify_signature_bytes(message_hash, signature, public_key)

    def _create_cache_key(
        self, message: bytes, signature: bytes, public_key: bytes, algorithm: str
    ) -> str:
        """Create cache key for verification result."""
        key_data = f"{algorithm}:{message.hex()}:{signature.hex()}:{public_key.hex()}"
        return hashlib.sha256(key_data.encode()).hexdigest()

    @OptimizationFallback
    async def verify_signatures_parallel(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """
        Verify multiple signatures in parallel.

        Args:
            verifications: List of (message, signature, public_key, algorithm) tuples

        Returns:
            List of verification results
        """
        if not self.optimization_manager.is_optimization_enabled(
            "crypto_parallel_verification"
        ):
            # Fallback to sequential verification
            results = []
            for message, signature, public_key, algorithm in verifications:
                result = self.verify_signature(
                    message, signature, public_key, algorithm
                )
                results.append(result)
            return results

        # Parallel verification
        loop = asyncio.get_event_loop()
        tasks = []

        for message, signature, public_key, algorithm in verifications:
            task = loop.run_in_executor(
                self.executor,
                self.verify_signature,
                message,
                signature,
                public_key,
                algorithm,
            )
            tasks.append(task)

        results = await asyncio.gather(*tasks)
        self.metrics["parallel_verifications"] += len(verifications)

        return results

    @OptimizationFallback
    def verify_signatures_batch(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """Verify in input order, including calls made from an active event loop."""
        return self._vectorized_verification(verifications)

    def _vectorized_verification(
        self, verifications: List[Tuple[bytes, bytes, bytes, str]]
    ) -> List[bool]:
        """Keep each result aligned with the corresponding message and key."""
        return [self.verify_signature(message, signature, key, algorithm)
                for message, signature, key, algorithm in verifications]

    def _vectorized_secp256k1_verification(
        self, group: List[Tuple[int, bytes, bytes, bytes]]
    ) -> List[bool]:
        return [self.verify_signature(message, signature, key, "secp256k1")
                for _, message, signature, key in group]

    def hash_data(self, data: bytes, algorithm: str = "sha256") -> bytes:
        return hash_bytes(data, algorithm)

    def hash_data_batch(
        self, data_list: List[bytes], algorithm: str = "sha256"
    ) -> List[bytes]:
        """Hash multiple data items in batch."""
        if NUMPY_AVAILABLE and len(data_list) > 10:
            return self._vectorized_hashing(data_list, algorithm)
        else:
            return [self.hash_data(data, algorithm) for data in data_list]

    def _vectorized_hashing(
        self, data_list: List[bytes], algorithm: str
    ) -> List[bytes]:
        """Vectorized hashing for large batches."""
        results = []

        # Process in chunks for memory efficiency
        chunk_size = 1000
        for i in range(0, len(data_list), chunk_size):
            chunk = data_list[i : i + chunk_size]
            chunk_results = [self.hash_data(data, algorithm) for data in chunk]
            results.extend(chunk_results)

        return results

    def generate_keypair(self, algorithm: str = "secp256k1") -> Tuple[bytes, bytes]:
        """Generate keypair with optimization."""
        if algorithm == "secp256k1":
            if SECP256K1_AVAILABLE:
                private_key = secp256k1.PrivateKey()
                public_key = private_key.pubkey.serialize()
                return private_key.private_key, public_key
            else:
                # Fallback key generation
                from .signatures import PrivateKey

                private_key = PrivateKey.generate()
                return private_key.to_bytes(), private_key.get_public_key().to_bytes()
        elif algorithm == "ed25519":
            if CRYPTOGRAPHY_AVAILABLE:
                private_key = ed25519.Ed25519PrivateKey.generate()
                public_key = private_key.public_key().public_bytes(
                    encoding=serialization.Encoding.Raw,
                    format=serialization.PublicFormat.Raw,
                )
                return (
                    private_key.private_bytes(
                        encoding=serialization.Encoding.Raw,
                        format=serialization.PrivateFormat.Raw,
                        encryption_algorithm=serialization.NoEncryption(),
                    ),
                    public_key,
                )
            else:
                import secrets

                private_key = secrets.token_bytes(32)
                public_key = secrets.token_bytes(32)
                return private_key, public_key
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

    def aggregate_signatures(
        self, signatures: List[bytes], public_keys: List[bytes], message_hash: bytes
    ) -> AggregatedSignature:
        """Verify an ECDSA batch while retaining all original signatures.

        This is batch verification, not a compact cryptographic aggregate.
        """
        return self._verify_signatures_sequential(signatures, public_keys, message_hash)

    def _verify_signatures_sequential(self, signatures, public_keys, message_hash):
        result = AggregatedSignature(
            signatures=list(signatures), public_keys=list(public_keys), message_hash=message_hash,
        )
        result.aggregated_signature = self._combine_signatures(result.signatures)
        result.verification_result = self._verify_aggregated_signature(result)
        return result

    def _combine_signatures(self, signatures: List[bytes]) -> bytes:
        """Encode the full signature batch without lossy XOR combination."""
        if any(len(signature) != 64 for signature in signatures):
            return b""
        return b"".join(signatures)

    def _verify_aggregated_signature(self, aggregated: AggregatedSignature) -> bool:
        if not aggregated.signatures or len(aggregated.signatures) != len(aggregated.public_keys):
            return False
        if aggregated.aggregated_signature != self._combine_signatures(aggregated.signatures):
            return False
        return all(self._verify_single_signature(signature, key, aggregated.message_hash)
                   for signature, key in zip(aggregated.signatures, aggregated.public_keys))

    def sign_data(
        self, data: bytes, private_key: bytes, algorithm: str = "secp256k1"
    ) -> bytes:
        """Sign bytes using the same raw signature format as verification."""
        if algorithm in {"secp256k1", "ecdsa"}:
            from .signatures import PrivateKey
            return PrivateKey.from_bytes(private_key).sign(data).to_bytes()
        if algorithm == "ed25519":
            return ed25519.Ed25519PrivateKey.from_private_bytes(private_key).sign(data)
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    def _update_verification_metrics(self, verification_time: float):
        """Update verification performance metrics."""
        with self._metrics_lock:
            total_verifications = self.metrics["total_verifications"]
            if total_verifications == 0:
                self.metrics["avg_verification_time"] = verification_time
            else:
                current_avg = self.metrics["avg_verification_time"]
                self.metrics["avg_verification_time"] = (
                    current_avg * (total_verifications - 1) + verification_time
                ) / total_verifications

    def clear_cache(self):
        """Clear verification cache."""
        with self.cache_lock:
            self.verification_cache.clear()
            self.metrics["cache_hits"] = 0
            self.metrics["cache_misses"] = 0

    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get comprehensive performance metrics."""
        total_verifications = self.metrics["total_verifications"]
        cache_hit_rate = 0.0
        if total_verifications > 0:
            cache_hit_rate = self.metrics["cache_hits"] / total_verifications

        return {
            **self.metrics,
            "cache_hit_rate": cache_hit_rate,
            "cache_size": len(self.verification_cache),
            "hardware_acceleration_available": self.hardware_acceleration_available,
            "optimization_enabled": {
                "parallel_verification": self.optimization_manager.is_optimization_enabled(
                    "crypto_parallel_verification"
                ),
                "result_caching": self.config.enable_result_caching,
                "hardware_acceleration": self.config.enable_hardware_acceleration,
                "vectorized_operations": self.config.enable_vectorized_operations,
            },
        }

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, "executor"):
            self.executor.shutdown(wait=False)
