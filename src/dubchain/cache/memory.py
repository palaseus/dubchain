"""Thread-safe bounded memory caches with fixed and sliding expiration."""

from collections import OrderedDict, defaultdict
import fnmatch
import math
from dataclasses import replace
import pickle
import re
import sys
import threading
import time
import weakref
import zlib

from .core import (
    CacheBackend,
    CacheConfig,
    CacheEntry,
    CacheExpiredError,
    CacheFullError,
    CacheMissError,
    CachePolicy,
    EvictionPolicy,
)


class MemoryCache(CacheBackend):
    def __init__(self, config=None, *, max_size=None):
        config = config or CacheConfig(policy=CachePolicy(max_size=max_size or 1000))
        super().__init__(config)
        self._cache = OrderedDict()
        self._access_order = []
        self._size_bytes = 0
        self._frequencies = {}
        self._frequency_groups = defaultdict(set)
        self._expired = OrderedDict()
        self._running = False
        self._cleanup_interval = 1.0
        self._cleanup_thread = None
        self._stop_event = threading.Event()
        self._sliding_ttl = False

    def _encode(self, value):
        if (
            self.config.policy.enable_serialization
            or self.config.policy.enable_compression
        ):
            # These bytes are produced locally and never read from external storage.
            data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            if self.config.policy.enable_compression:
                data = zlib.compress(data)
            return data, len(data)
        return value, sys.getsizeof(value)

    def _decode(self, value):
        if self.config.policy.enable_compression:
            value = zlib.decompress(value)
        if (
            self.config.policy.enable_serialization
            or self.config.policy.enable_compression
        ):
            return pickle.loads(value)
        return value

    def _remove(self, key, *, expired=False):
        entry = self._cache.pop(key, None)
        if entry is None:
            return False
        self._size_bytes -= entry.size_bytes
        if key in self._access_order:
            self._access_order.remove(key)
        freq = self._frequencies.pop(key, 0)
        self._frequency_groups[freq].discard(key)
        if not self._frequency_groups[freq]:
            del self._frequency_groups[freq]
        if expired:
            self.stats.expirations += 1
            self._expired[key] = None
            while len(self._expired) > self.config.policy.max_size:
                self._expired.popitem(last=False)
        self._sync_stats()
        return True

    def _sync_stats(self):
        self.stats.entry_count = len(self._cache)
        self.stats.memory_usage_bytes = self._size_bytes
        self.stats.total_size_bytes = self._size_bytes

    def _purge(self):
        for key, entry in list(self._cache.items()):
            if entry.is_expired():
                self._remove(key, expired=True)

    def get(self, key):
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and entry.is_expired():
                self._remove(key, expired=True)
                entry = None
            if entry is None:
                self._update_stats_on_miss()
                if key in self._expired:
                    raise CacheExpiredError(f"Key '{key}' expired in cache")
                raise CacheMissError(f"Key '{key}' not found in cache")
            value = self._decode(entry.value)
            old_frequency = self._frequencies[key]
            self._frequency_groups[old_frequency].discard(key)
            if not self._frequency_groups[old_frequency]:
                del self._frequency_groups[old_frequency]
            self._frequencies[key] = old_frequency + 1
            self._frequency_groups[old_frequency + 1].add(key)
            entry.update_access()
            if self._sliding_ttl:
                entry.created_at = entry.accessed_at
            self._cache.move_to_end(key)
            self._access_order.remove(key)
            self._access_order.append(key)
            self._update_stats_on_hit()
            return value

    def get_entry(self, key):
        """Return value and remaining TTL atomically for hierarchy promotion."""
        with self._lock:
            value = self.get(key)
            entry = self._cache[key]
            remaining = (
                None
                if entry.ttl is None
                else max(0.0, entry.created_at + entry.ttl - time.time())
            )
            deadline = min(
                entry.created_at + entry.ttl if entry.ttl is not None else float("inf"),
                entry.max_expires_at
                if entry.max_expires_at is not None
                else float("inf"),
            )
            return replace(
                entry,
                value=value,
                ttl=remaining,
                tags=set(entry.tags),
                max_expires_at=deadline,
            )

    def set(self, key, value, ttl=None, tags=None, *, expires_at=None):
        ttl = self.config.policy.default_ttl if ttl is None else ttl
        if ttl is not None and (not math.isfinite(ttl) or ttl < 0):
            raise ValueError("Cache TTL must be finite and non-negative")
        encoded, size = self._encode(value)
        size += len(str(key).encode("utf-8"))
        if size > self.config.policy.max_memory_bytes:
            raise CacheFullError("Value exceeds cache memory limit")
        # Prepare all fallible entry fields before replacing or evicting values.
        entry = CacheEntry(
            key,
            encoded,
            ttl=ttl,
            tags=set(tags or ()),
            size_bytes=size,
            max_expires_at=expires_at,
        )
        with self._lock:
            self._purge()
            self._remove(key)
            self._expired.pop(key, None)
            while self._cache and (
                len(self._cache) >= self.config.policy.max_size
                or self._size_bytes + size > self.config.policy.max_memory_bytes
            ):
                self._evict()
            self._cache[key] = entry
            self._access_order.append(key)
            self._frequencies[key] = 0
            self._frequency_groups[0].add(key)
            self._size_bytes += size
            self._sync_stats()
            self._update_stats_on_set()

    def _evict(self):
        policy = self.config.policy.eviction_policy
        if policy == EvictionPolicy.LFU:
            key = min(
                self._cache,
                key=lambda k: (self._frequencies[k], self._cache[k].accessed_at),
            )
        elif policy == EvictionPolicy.FIFO:
            key = min(self._cache, key=lambda k: self._cache[k].created_at)
        elif policy == EvictionPolicy.LIFO:
            key = max(self._cache, key=lambda k: self._cache[k].created_at)
        elif policy == EvictionPolicy.TTL:
            key = min(
                self._cache,
                key=lambda k: (
                    self._cache[k].created_at
                    + (
                        self._cache[k].ttl
                        if self._cache[k].ttl is not None
                        else float("inf")
                    )
                ),
            )
        else:
            key = next(iter(self._cache))
        self._remove(key)
        self._update_stats_on_evict()

    def delete(self, key):
        with self._lock:
            self._expired.pop(key, None)
            removed = self._remove(key)
            if removed:
                self._update_stats_on_delete()
            return removed

    def exists(self, key):
        with self._lock:
            if key in self._cache and self._cache[key].is_expired():
                self._remove(key, expired=True)
            return key in self._cache

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._expired.clear()
            self._access_order.clear()
            self._frequencies.clear()
            self._frequency_groups.clear()
            self._size_bytes = 0
            self._sync_stats()

    def keys(self):
        with self._lock:
            self._purge()
            return list(self._cache)

    def size(self):
        return len(self.keys())

    def memory_usage(self):
        with self._lock:
            self._purge()
            return self._size_bytes

    def get_stats(self):
        with self._lock:
            self._purge()
            self._sync_stats()
            return super().get_stats()

    def invalidate_by_tag(self, tag):
        with self._lock:
            keys = [key for key, entry in self._cache.items() if tag in entry.tags]
            return sum(self.delete(key) for key in keys)

    def invalidate_by_pattern(self, pattern):
        # Shell wildcards are the primary API; retain legacy regex .* patterns.
        matches = (
            re.compile(pattern).fullmatch
            if ".*" in pattern
            else lambda key: fnmatch.fnmatchcase(key, pattern)
        )
        with self._lock:
            return sum(self.delete(key) for key in list(self._cache) if matches(key))

    def optimize(self):
        with self._lock:
            self._purge()

    def start(self):
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        ref, event, interval = (
            weakref.ref(self),
            self._stop_event,
            self._cleanup_interval,
        )

        def cleanup():
            while not event.wait(interval):
                cache = ref()
                if cache is None:
                    break
                cache.optimize()
                del cache

        self._cleanup_thread = threading.Thread(target=cleanup, daemon=True)
        self._cleanup_thread.start()

    def stop(self):
        self._running = False
        self._stop_event.set()
        if (
            self._cleanup_thread
            and self._cleanup_thread is not threading.current_thread()
        ):
            self._cleanup_thread.join(timeout=2)

    def shutdown(self):
        self.stop()
        self.clear()


class LRUCache(MemoryCache):
    def __init__(self, config):
        super().__init__(config)
        self.config = replace(
            config, policy=replace(config.policy, eviction_policy=EvictionPolicy.LRU)
        )


class LFUCache(MemoryCache):
    def __init__(self, config):
        super().__init__(config)
        self.config = replace(
            config, policy=replace(config.policy, eviction_policy=EvictionPolicy.LFU)
        )


class TTLCache(MemoryCache):
    def __init__(self, config=None, default_ttl=None):
        super().__init__(config)
        if default_ttl is not None:
            self.config = replace(
                self.config, policy=replace(self.config.policy, default_ttl=default_ttl)
            )
        self._sliding_ttl = True
        self.start()
