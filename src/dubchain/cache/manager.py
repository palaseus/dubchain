"""Cache hierarchy coordination with TTL-preserving promotion."""

from dataclasses import dataclass, field, fields
import threading
import time

from .core import CacheError, CacheLevel, CacheMissError, CacheStats
from .memory import MemoryCache


@dataclass
class CacheHierarchy:
    levels: list = field(default_factory=lambda: list(CacheLevel))
    promote_on_hit: bool = True
    demote_on_evict: bool = True
    cross_level_invalidation: bool = True
    async_operations: bool = False
    batch_operations: bool = True
    batch_size: int = 100
    enable_hierarchy_stats: bool = True
    stats_interval: float = 60.0


class CacheManager:
    def __init__(self, hierarchy=None):
        self.hierarchy = hierarchy or CacheHierarchy()
        self._caches = {}
        self._quarantined = set()
        self._lock = threading.RLock()
        self._running = False
        self._stats_thread = None

    def add_cache(self, level, cache):
        if level not in self.hierarchy.levels:
            raise CacheError("Cache level is not in the hierarchy")
        with self._lock:
            self._caches[level] = cache
            self._quarantined.discard(level)

    def remove_cache(self, level):
        with self._lock:
            self._quarantined.discard(level)
            return self._caches.pop(level, None)

    def get_cache(self, level):
        with self._lock:
            return self._caches.get(level)

    def _targets(self, level=None, required=False):
        with self._lock:
            if level is not None:
                if level in self._quarantined:
                    if required:
                        raise CacheError(
                            f"Cache at level {level} requires recovery after invalidation failed"
                        )
                    return []
                cache = self._caches.get(level)
                if cache is None and required:
                    raise CacheError(f"No cache at level {level}")
                return [cache] if cache is not None else []
            return [
                self._caches[level]
                for level in self.hierarchy.levels
                if level in self._caches and level not in self._quarantined
            ]

    def get(self, key, level=None):
        with self._lock:
            if level is not None:
                return self._targets(level, required=True)[0].get(key)
            for current in self.hierarchy.levels:
                if current in self._quarantined:
                    continue
                cache = self._caches.get(current)
                if cache is None:
                    continue
                try:
                    if hasattr(cache, "get_entry"):
                        entry = cache.get_entry(key)
                        value, ttl, tags = entry.value, entry.ttl, entry.tags
                        promotable = True
                    else:
                        value = cache.get(key)
                        # Without TTL metadata promotion could resurrect expired data.
                        promotable = False
                    if self.hierarchy.promote_on_hit and promotable:
                        self._promote_to_higher_levels(
                            key,
                            value,
                            current,
                            ttl=ttl,
                            tags=tags,
                            expires_at=entry.max_expires_at,
                        )
                    return value
                except CacheMissError:
                    continue
            raise CacheMissError(f"Key '{key}' not found in cache hierarchy")

    def _promote_to_higher_levels(
        self, key, value, source_level, ttl=None, tags=None, expires_at=None
    ):
        if source_level not in self.hierarchy.levels:
            return
        for level in self.hierarchy.levels[: self.hierarchy.levels.index(source_level)]:
            if level in self._quarantined:
                continue
            cache = self._caches.get(level)
            if cache is not None:
                try:
                    if isinstance(cache, MemoryCache):
                        cache.set(key, value, ttl=ttl, tags=tags, expires_at=expires_at)
                    elif expires_at is None or expires_at == float("inf"):
                        cache.set(key, value, ttl=ttl, tags=tags)
                except Exception:
                    # Promotion is optional; a bounded upper layer must not
                    # prevent serving a valid value from a lower layer. An
                    # upper-layer serializer may also reject a valid raw value.
                    continue

    def set(self, key, value, level=None, ttl=None, tags=None):
        with self._lock:
            targets = self._targets(level, required=level is not None)
            try:
                if level is not None and self.hierarchy.cross_level_invalidation:
                    for cache in self._targets():
                        if cache not in targets:
                            cache.delete(key)
                for cache in targets:
                    cache.set(key, value, ttl=ttl, tags=tags)
            except Exception:
                # A partial write must not leave an old lower-level value that
                # could become visible after the newer upper-level entry expires.
                for failed_level, cache in list(self._caches.items()):
                    try:
                        cache.delete(key)
                    except Exception:
                        # A recovered remote server could otherwise return its
                        # old value after an unconfirmed invalidation.
                        self._quarantined.add(failed_level)
                raise

    def delete(self, key, level=None):
        return bool(self._invalidate("delete", key, level=level))

    def _invalidate(self, method, *args, level=None):
        """Attempt every target, quarantining any unconfirmed invalidation."""
        with self._lock:
            changed = 0
            first_error = None
            for current, cache in self._caches.items():
                if level is not None and current != level:
                    continue
                try:
                    result = getattr(cache, method)(*args)
                    if result is not None:
                        changed += int(result)
                except Exception as exc:
                    self._quarantined.add(current)
                    if first_error is None:
                        first_error = exc
            if first_error is not None:
                raise first_error
            return changed

    def exists(self, key, level=None):
        with self._lock:
            return any(cache.exists(key) for cache in self._targets(level))

    def clear(self, level=None):
        self._invalidate("clear", level=level)

    def size(self, level=None):
        with self._lock:
            return sum(cache.size() for cache in self._targets(level))

    def keys(self, level=None):
        with self._lock:
            return list(
                dict.fromkeys(
                    key for cache in self._targets(level) for key in cache.keys()
                )
            )

    def invalidate_by_tag(self, tag, level=None):
        return self._invalidate("invalidate_by_tag", tag, level=level)

    def invalidate_by_pattern(self, pattern, level=None):
        return self._invalidate("invalidate_by_pattern", pattern, level=level)

    def warm_up(self, keys, level=None):
        return sum(cache.warm_up(keys) for cache in self._targets(level))

    def optimize(self, level=None):
        for cache in self._targets(level):
            cache.optimize()

    def get_hierarchy_stats(self):
        with self._lock:
            return {level: cache.get_stats() for level, cache in self._caches.items()}

    def get_combined_stats(self):
        combined = CacheStats()
        for stats in self.get_hierarchy_stats().values():
            for item in fields(CacheStats):
                if item.name not in {
                    "hit_rate",
                    "miss_rate",
                    "cache_efficiency",
                    "memory_efficiency",
                    "average_execution_time",
                }:
                    setattr(
                        combined,
                        item.name,
                        getattr(combined, item.name) + getattr(stats, item.name),
                    )
        combined.update_hit_rate()
        return combined

    def health_check(self):
        with self._lock:
            snapshot = list(self._caches.items())
            quarantined = self._quarantined.copy()
        levels = {
            level.value: (
                cache.health_check()
                if level not in quarantined
                else {
                    "status": "unhealthy",
                    "error": "Invalidation failed; explicit recovery required",
                }
            )
            for level, cache in snapshot
        }
        return {
            "status": "healthy"
            if all(item["status"] == "healthy" for item in levels.values())
            else "degraded",
            "levels": levels,
            "combined_stats": self.get_combined_stats(),
            "timestamp": time.time(),
        }

    def shutdown(self):
        self._running = False
        with self._lock:
            caches = list(self._caches.values())
        for cache in caches:
            cache.shutdown()

    def __enter__(self):
        self._running = True
        return self

    def __exit__(self, *_):
        self.shutdown()
