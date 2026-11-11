"""Cache contracts, configuration, entries and statistics."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
import threading
import time
import math


class CacheError(Exception):
    pass


class CacheMissError(CacheError):
    pass


class CacheExpiredError(CacheMissError):
    pass


class CacheFullError(CacheError):
    pass


class CacheLevel(Enum):
    L1 = "l1"
    L2 = "l2"
    L3 = "l3"
    L4 = "l4"


class EvictionPolicy(Enum):
    LRU = "lru"
    LFU = "lfu"
    FIFO = "fifo"
    LIFO = "lifo"
    TTL = "ttl"


@dataclass
class CachePolicy:
    max_size: int = 1000
    max_memory_bytes: int = 100 * 1024 * 1024
    eviction_policy: EvictionPolicy = EvictionPolicy.LRU
    default_ttl: float | None = None
    enable_compression: bool = False
    enable_serialization: bool = True
    enable_statistics: bool = True
    enable_analytics: bool = False
    enable_tag_invalidation: bool = True

    def __post_init__(self):
        if self.max_size <= 0 or self.max_memory_bytes <= 0:
            raise ValueError("Cache size and memory limits must be positive")
        if self.default_ttl is not None and (
            not math.isfinite(self.default_ttl) or self.default_ttl < 0
        ):
            raise ValueError("Cache TTL must be non-negative")


@dataclass
class CacheConfig:
    name: str = "default"
    level: CacheLevel = CacheLevel.L2
    policy: CachePolicy = field(default_factory=CachePolicy)
    backend_type: str = "memory"
    backend_config: dict = field(default_factory=dict)
    enable_async: bool = False
    max_concurrent_operations: int = 100
    operation_timeout: float = 5.0
    enable_monitoring: bool = True
    metrics_interval: float = 60.0
    log_level: str = "INFO"
    enable_clustering: bool = False
    cluster_nodes: list = field(default_factory=list)
    replication_factor: int = 1
    consistency_level: str = "eventual"

    def __post_init__(self):
        if not self.name or self.metrics_interval <= 0 or self.operation_timeout <= 0:
            raise ValueError("Cache name and positive time intervals are required")


@dataclass
class CacheEntry:
    key: str
    value: object
    created_at: float = field(default_factory=lambda: time.time())
    accessed_at: float = field(default_factory=lambda: time.time())
    ttl: float | None = None
    access_count: int = 0
    size_bytes: int = 0
    tags: set = field(default_factory=set)
    metadata: dict = field(default_factory=dict)
    max_expires_at: float | None = None

    def __post_init__(self):
        if self.ttl is not None and (not math.isfinite(self.ttl) or self.ttl < 0):
            raise ValueError("Cache TTL must be finite and non-negative")

    def is_expired(self):
        return (self.ttl is not None and time.time() >= self.created_at + self.ttl) or (
            self.max_expires_at is not None and time.time() >= self.max_expires_at
        )

    def update_access(self):
        self.accessed_at = time.time()
        self.access_count += 1

    def get_age(self):
        return time.time() - self.created_at

    def get_idle_time(self):
        return time.time() - self.accessed_at


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    sets: int = 0
    deletes: int = 0
    evictions: int = 0
    expirations: int = 0
    total_requests: int = 0
    total_size_bytes: int = 0
    entry_count: int = 0
    memory_usage_bytes: int = 0
    average_execution_time: float = 0.0
    hit_rate: float = 0.0
    miss_rate: float = 0.0
    cache_efficiency: float = 0.0
    memory_efficiency: float = 0.0

    @property
    def memory_usage(self):
        return self.memory_usage_bytes

    def update_hit_rate(self):
        self.total_requests = self.hits + self.misses
        self.hit_rate = self.hits / self.total_requests if self.total_requests else 0.0
        self.miss_rate = (
            self.misses / self.total_requests if self.total_requests else 0.0
        )
        self.cache_efficiency = self.hit_rate


class CacheBackend(ABC):
    def __init__(self, config: CacheConfig):
        self.config = config
        self.stats = CacheStats()
        self._lock = threading.RLock()

    @abstractmethod
    def get(self, key): ...

    @abstractmethod
    def set(self, key, value, ttl=None, tags=None): ...

    @abstractmethod
    def delete(self, key): ...

    @abstractmethod
    def exists(self, key): ...

    @abstractmethod
    def clear(self): ...

    @abstractmethod
    def size(self): ...

    @abstractmethod
    def keys(self): ...

    def _increment(self, field_name):
        with self._lock:
            if self.config.policy.enable_statistics:
                setattr(self.stats, field_name, getattr(self.stats, field_name) + 1)
                self.stats.update_hit_rate()

    def _update_stats_on_hit(self):
        self._increment("hits")

    def _update_stats_on_miss(self):
        self._increment("misses")

    def _update_stats_on_set(self):
        self._increment("sets")

    def _update_stats_on_delete(self):
        self._increment("deletes")

    def _update_stats_on_evict(self):
        self._increment("evictions")

    def get_stats(self):
        with self._lock:
            self.stats.update_hit_rate()
            return replace(self.stats)

    def invalidate_by_tag(self, tag):
        raise CacheError("This cache backend does not support tags")

    def invalidate_by_pattern(self, pattern):
        raise CacheError("This cache backend does not support pattern invalidation")

    def warm_up(self, keys):
        return 0  # A data source is required; use CacheWarmer to populate values.

    def optimize(self):
        pass

    def health_check(self):
        return {
            "status": "healthy",
            "stats": self.get_stats(),
            "timestamp": time.time(),
        }

    def stop(self):
        pass

    def shutdown(self):
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()


def __getattr__(name):
    if name == "Cache":
        from .memory import MemoryCache

        return MemoryCache
    raise AttributeError(name)
