"""Optional network caches with bounded, data-only JSON serialization.

Servers must be trusted and authenticated. Cache values never deserialize Python
objects. Memcached namespace enumeration is unsupported and fails explicitly.
"""

from abc import abstractmethod
import json
import logging
import math
import time
from urllib.parse import urlsplit
import zlib

from .core import CacheBackend, CacheError, CacheMissError

logger = logging.getLogger(__name__)


def _reject_nonfinite(value):
    raise ValueError(f"Non-finite JSON value: {value}")


def _parse_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        _reject_nonfinite(value)
    return parsed


def _validate_json(value, depth=0):
    if depth > 100:
        raise ValueError("Cache JSON nesting exceeds 100 levels")
    if value is None or type(value) in (str, bool, int, float):
        return
    if isinstance(value, list):
        for item in value:
            _validate_json(item, depth + 1)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _validate_json(item, depth + 1)
        return
    raise ValueError("Cache values must be JSON data with string object keys")


class DistributedCache(CacheBackend):
    def __init__(self, config):
        super().__init__(config)
        self._serializer = json if config.policy.enable_serialization else None
        self._compressor = zlib if config.policy.enable_compression else None
        self._key_tags = {}

    @abstractmethod
    def _get_connection(self): ...

    @abstractmethod
    def _execute_command(self, command, *args): ...

    def _serialize(self, value):
        try:
            if self._serializer:
                _validate_json(value)
                data = self._serializer.dumps(value, allow_nan=False).encode("utf-8")
            else:
                if not isinstance(value, (bytes, bytearray, memoryview)):
                    raise TypeError("Raw cache values must be bytes")
                data = bytes(value)
            if len(data) > self.config.policy.max_memory_bytes:
                raise ValueError("Cache value exceeds configured memory limit")
            return self._compressor.compress(data) if self._compressor else data
        except Exception as exc:
            raise CacheError(f"Serialization failed: {exc}") from exc

    def _deserialize(self, data):
        try:
            limit = self.config.policy.max_memory_bytes
            if len(data) > limit:
                raise ValueError("Cache payload exceeds configured memory limit")
            if self._compressor:
                decompressor = self._compressor.decompressobj()
                data = decompressor.decompress(data, limit + 1)
                if (
                    len(data) > limit
                    or not decompressor.eof
                    or decompressor.unused_data
                ):
                    raise ValueError("Invalid or oversized compressed cache payload")
            value = (
                self._serializer.loads(
                    data, parse_constant=_reject_nonfinite, parse_float=_parse_float
                )
                if self._serializer
                else bytes(data)
            )
            if self._serializer:
                _validate_json(value)
            return value
        except Exception as exc:
            raise CacheError(f"Deserialization failed: {exc}") from exc

    def _encode_key(self, key):
        if not isinstance(key, str) or not key or key.startswith("tag:"):
            raise CacheError(
                "Cache keys must be nonempty strings outside the reserved tag namespace"
            )
        return f"{self.config.name}:{key}"

    def _decode_key(self, key):
        if isinstance(key, bytes):
            key = key.decode("utf-8")
        return key.removeprefix(f"{self.config.name}:")

    def get(self, key):
        try:
            data = self._execute_command("GET", self._encode_key(key))
            if data is None:
                self._update_stats_on_miss()
                raise CacheMissError(f"Key '{key}' not found in cache")
            value = self._deserialize(data)
            self._update_stats_on_hit()
            return value
        except CacheMissError:
            raise
        except Exception as exc:
            raise CacheError(f"Failed to get key '{key}': {exc}") from exc

    def set(self, key, value, ttl=None, tags=None):
        try:
            ttl = self.config.policy.default_ttl if ttl is None else ttl
            if ttl is not None and (not math.isfinite(ttl) or ttl < 0):
                raise ValueError("TTL must be finite and non-negative")
            encoded, data = self._encode_key(key), self._serialize(value)
            if ttl is None:
                stored = self._execute_command("SET", encoded, data)
            elif ttl <= 0:
                self.delete(key)
                return
            else:
                stored = self._execute_command("SETEX", encoded, math.ceil(ttl), data)
            if stored is False or stored is None:
                raise CacheError("Server did not acknowledge the cache write")
            if tags and self.config.policy.enable_tag_invalidation:
                self._store_tags(encoded, tags)
            self._update_stats_on_set()
        except Exception as exc:
            raise CacheError(f"Failed to set key '{key}': {exc}") from exc

    def delete(self, key):
        try:
            encoded = self._encode_key(key)
            deleted = bool(self._execute_command("DEL", encoded))
            if self.config.policy.enable_tag_invalidation:
                self._cleanup_tags(encoded)
            if deleted:
                self._update_stats_on_delete()
            return deleted
        except Exception as exc:
            raise CacheError(f"Failed to delete key '{key}': {exc}") from exc

    def exists(self, key):
        try:
            return bool(self._execute_command("EXISTS", self._encode_key(key)))
        except Exception as exc:
            raise CacheError(
                f"Failed to check existence of key '{key}': {exc}"
            ) from exc

    def _data_keys(self, pattern="*"):
        prefix = f"{self.config.name}:"
        keys = self._execute_command("KEYS", prefix + pattern) or []
        return [
            key
            for key in keys
            if (key.decode() if isinstance(key, bytes) else key).startswith(prefix)
            and not (key.decode() if isinstance(key, bytes) else key).startswith(
                prefix + "tag:"
            )
        ]

    def clear(self):
        try:
            keys = self._data_keys()
            if keys:
                self._execute_command("DEL", *keys)
        except Exception as exc:
            raise CacheError(f"Failed to clear cache: {exc}") from exc

    def size(self):
        try:
            return len(self._data_keys())
        except Exception as exc:
            raise CacheError(f"Failed to get cache size: {exc}") from exc

    def keys(self):
        try:
            return [self._decode_key(key) for key in self._data_keys()]
        except Exception as exc:
            raise CacheError(f"Failed to get cache keys: {exc}") from exc

    def _store_tags(self, key, tags):
        try:
            for tag in tags:
                self._execute_command("SADD", f"{self.config.name}:tag:{tag}", key)
            with self._lock:
                if len(self._key_tags) >= self.config.policy.max_size:
                    self._key_tags.pop(next(iter(self._key_tags)))
                self._key_tags[key] = set(tags)
        except Exception as exc:
            logger.warning("Could not store cache tag metadata: %s", exc)

    def _cleanup_tags(self, key):
        with self._lock:
            tags = self._key_tags.pop(key, ())
        for tag in tags:
            self._execute_command("SREM", f"{self.config.name}:tag:{tag}", key)

    def invalidate_by_tag(self, tag):
        try:
            tag_key = f"{self.config.name}:tag:{tag}"
            keys = self._execute_command("SMEMBERS", tag_key) or []
            prefix = f"{self.config.name}:"
            keys = [
                key
                for key in keys
                if (key.decode() if isinstance(key, bytes) else key).startswith(prefix)
                and not (key.decode() if isinstance(key, bytes) else key).startswith(
                    prefix + "tag:"
                )
            ]
            if not keys:
                return 0
            deleted = self._execute_command("DEL", *keys)
            self._execute_command("DEL", tag_key)
            return int(deleted)
        except Exception as exc:
            raise CacheError(f"Failed to invalidate by tag: {exc}") from exc

    def invalidate_by_pattern(self, pattern):
        try:
            keys = self._data_keys(pattern)
            return int(self._execute_command("DEL", *keys)) if keys else 0
        except Exception as exc:
            raise CacheError(f"Failed to invalidate by pattern: {exc}") from exc


class RedisCache(DistributedCache):
    def __init__(self, config):
        super().__init__(config)
        try:
            import redis
        except ImportError as exc:
            raise CacheError(
                "Redis library not installed; install dubchain[cache]"
            ) from exc
        options = dict(config.backend_config.get("redis", {}))
        if "timeout" in options:
            options["socket_timeout"] = options.pop("timeout")
        if "connect_timeout" in options:
            options["socket_connect_timeout"] = options.pop("connect_timeout")
        options.setdefault("socket_timeout", config.operation_timeout)
        options.setdefault("socket_connect_timeout", config.operation_timeout)
        try:
            self._redis_client = redis.Redis(**options)
            self._redis_client.ping()
        except Exception as exc:
            raise CacheError(f"Failed to connect to Redis: {exc}") from exc

    def _get_connection(self):
        return self._redis_client

    def _execute_command(self, command, *args):
        try:
            if command == "KEYS":
                return list(self._redis_client.scan_iter(match=args[0], count=1000))
            return getattr(
                self._redis_client, "delete" if command == "DEL" else command.lower()
            )(*args)
        except Exception as exc:
            raise CacheError(f"Redis command failed: {exc}") from exc

    def health_check(self):
        try:
            return {
                "status": "healthy",
                **self._redis_client.info(),
                "stats": self.get_stats(),
                "timestamp": time.time(),
            }
        except Exception as exc:
            return {"status": "unhealthy", "error": str(exc), "timestamp": time.time()}

    def stop(self):
        self._redis_client.close()


class MemcachedCache(DistributedCache):
    def __init__(self, config):
        super().__init__(config)
        try:
            import pymemcache
        except ImportError as exc:
            raise CacheError(
                "Memcached library not installed; install dubchain[cache]"
            ) from exc
        options = config.backend_config.get("memcached", {})
        servers = options.get("servers", ["localhost:11211"])
        if len(servers) != 1:
            raise CacheError("Configure one Memcached server per cache instance")
        server = urlsplit("//" + servers[0])
        try:
            self._memcached_client = pymemcache.Client(
                (server.hostname, server.port or 11211),
                connect_timeout=options.get(
                    "connect_timeout", config.operation_timeout
                ),
                timeout=options.get("timeout", config.operation_timeout),
                default_noreply=False,
            )
            self._memcached_client.get("test")
        except Exception as exc:
            raise CacheError(f"Failed to connect to Memcached: {exc}") from exc

    def _get_connection(self):
        return self._memcached_client

    def _execute_command(self, command, *args):
        with self._lock:
            return self._execute_locked(command, *args)

    def _execute_locked(self, command, *args):
        try:
            if command == "GET":
                return self._memcached_client.get(*args)
            if command == "SET":
                return self._memcached_client.set(*args)
            if command == "SETEX":
                # Memcached interprets values above 30 days as absolute Unix time.
                expiry = args[1]
                if expiry > 30 * 24 * 60 * 60:
                    expiry = math.ceil(time.time() + expiry)
                return self._memcached_client.set(args[0], args[2], expire=expiry)
            if command == "DEL":
                return (
                    self._memcached_client.delete(args[0])
                    if len(args) == 1
                    else sum(bool(self._memcached_client.delete(key)) for key in args)
                )
            if command == "EXISTS":
                return self._memcached_client.get(*args) is not None
            raise CacheError(f"Unsupported Memcached command: {command}")
        except CacheError:
            raise
        except Exception as exc:
            raise CacheError(f"Memcached command failed: {exc}") from exc

    def clear(self):
        if not self.config.backend_config.get("memcached", {}).get(
            "allow_flush_all", False
        ):
            raise CacheError(
                "Memcached clear requires an explicitly dedicated server (allow_flush_all)"
            )
        try:
            with self._lock:
                if not self._memcached_client.flush_all():
                    raise CacheError("Server did not acknowledge the cache flush")
        except Exception as exc:
            raise CacheError(f"Failed to clear Memcached cache: {exc}") from exc

    def size(self):
        raise CacheError("Memcached does not support namespace enumeration")

    def keys(self):
        raise CacheError("Memcached does not support namespace enumeration")

    def invalidate_by_tag(self, tag):
        raise CacheError("Memcached does not support tags")

    def invalidate_by_pattern(self, pattern):
        raise CacheError("Memcached does not support pattern invalidation")

    def health_check(self):
        try:
            return {
                "status": "healthy",
                **self._memcached_client.stats(),
                "stats": self.get_stats(),
                "timestamp": time.time(),
            }
        except Exception as exc:
            return {"status": "unhealthy", "error": str(exc), "timestamp": time.time()}

    def stop(self):
        self._memcached_client.close()
