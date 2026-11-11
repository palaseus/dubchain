"""Cache expiry, failure atomicity and external-data security regressions."""

import json
import pickle
from unittest.mock import Mock, patch
import zlib

import pytest

from dubchain.cache.core import (
    CacheConfig,
    CacheError,
    CacheFullError,
    CacheLevel,
    CacheMissError,
    CachePolicy,
)
from dubchain.cache.distributed import DistributedCache, MemcachedCache
from dubchain.cache.manager import CacheHierarchy, CacheManager
from dubchain.cache.memory import MemoryCache, TTLCache
from dubchain.cache.warming import (
    DatabaseWarmingDataSource,
    CacheWarmer,
    WarmingDataSource,
)


class LocalTransport(DistributedCache):
    """Network adapter stand-in; exercises the actual external-value codec."""

    def _get_connection(self):
        return None

    def _execute_command(self, command, *args):
        return None


def test_rejected_oversized_replacement_preserves_existing_value():
    cache = MemoryCache(CacheConfig(policy=CachePolicy(max_memory_bytes=128)))
    cache.set("key", "original")
    with pytest.raises(CacheFullError):
        cache.set("key", "x" * 1000)
    assert cache.get("key") == "original"
    assert cache.size() == 1


def test_hierarchy_promotion_preserves_tags_and_absolute_expiry():
    lower = MemoryCache()
    upper = TTLCache(default_ttl=100)
    upper.stop()
    manager = CacheManager(CacheHierarchy())
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    with patch("time.time", return_value=100):
        lower.set("key", "value", ttl=10, tags={"source"})
    with patch("time.time", return_value=105):
        assert manager.get("key") == "value"
    with patch("time.time", return_value=109):
        assert upper.get("key") == "value"
        assert upper._cache["key"].tags == {"source"}
    with patch("time.time", return_value=111):
        assert not lower.exists("key")
        with pytest.raises(CacheMissError):
            upper.get("key")


def test_network_codec_never_unpickles_remote_data():
    cache = LocalTransport(CacheConfig())
    payload = pickle.dumps({"unsafe_format": "pickle"})
    with patch("pickle.loads") as unpickle:
        with pytest.raises(CacheError, match="Deserialization failed"):
            cache._deserialize(payload)
        unpickle.assert_not_called()
    assert cache._deserialize(cache._serialize({"a": [1, "text", None, True]})) == {
        "a": [1, "text", None, True]
    }


def test_compressed_remote_values_are_bounded_before_decoding():
    cache = LocalTransport(
        CacheConfig(policy=CachePolicy(max_memory_bytes=128, enable_compression=True))
    )
    with pytest.raises(CacheError, match="oversized"):
        cache._deserialize(zlib.compress(b"x" * 10000))


def test_memcached_cannot_flush_shared_server_by_default():
    with patch("pymemcache.Client") as client:
        cache = MemcachedCache(CacheConfig())
        with pytest.raises(CacheError, match="dedicated server"):
            cache.clear()
        client.return_value.flush_all.assert_not_called()
        cache.stop()


def test_tag_invalidation_never_deletes_other_namespaces():
    cache = LocalTransport(CacheConfig(name="one"))
    with patch.object(
        cache, "_execute_command", side_effect=[["one:owned", "two:foreign"], 1, 1]
    ) as execute:
        assert cache.invalidate_by_tag("tag") == 1
    assert execute.call_args_list[1].args == ("DEL", "one:owned")


def test_warming_missing_keys_does_not_create_fabricated_entries():
    source = Mock(spec=WarmingDataSource)
    source.get_data.return_value = {"unexpected": "value"}
    cache = MemoryCache()
    warmer = CacheWarmer(cache)
    warmer.set_data_source(source)
    result = warmer.warm_cache(["requested"])
    assert result.success_count == 0 and result.failure_count == 1
    assert cache.size() == 0


def test_warming_database_identifiers_cannot_inject_sql():
    with pytest.raises(ValueError, match="identifier"):
        DatabaseWarmingDataSource(Mock(), "values; DROP TABLE users", "key", "value")


def test_repeated_expiry_metadata_remains_bounded():
    cache = MemoryCache(CacheConfig(policy=CachePolicy(max_size=3)))
    for index in range(100):
        cache.set(str(index), "value", ttl=0)
        assert not cache.exists(str(index))
    assert len(cache._expired) <= 3
    assert cache.memory_usage() == 0


@pytest.mark.parametrize("ttl", [float("nan"), float("inf"), -1])
def test_invalid_ttl_does_not_replace_cached_value(ttl):
    cache = MemoryCache()
    cache.set("key", "original")
    with pytest.raises(ValueError, match="TTL"):
        cache.set("key", "invalid", ttl=ttl)
    assert cache.get("key") == "original"


@pytest.mark.parametrize("payload", [b"NaN", b"Infinity", b"1e9999"])
def test_remote_nonfinite_numbers_are_rejected(payload):
    cache = LocalTransport(CacheConfig())
    with pytest.raises(CacheError, match="Non-finite"):
        cache._deserialize(payload)


def test_failed_hierarchy_write_cannot_fall_back_to_stale_data():
    manager = CacheManager()
    upper = MemoryCache()
    lower = MemoryCache(CacheConfig(policy=CachePolicy(max_memory_bytes=128)))
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    manager.set("key", "old")
    with pytest.raises(CacheFullError):
        manager.set("key", "new" * 1000)
    with pytest.raises(CacheMissError):
        manager.get("key")


def test_scoped_hierarchy_write_invalidates_other_copies():
    manager = CacheManager()
    upper, lower = MemoryCache(), MemoryCache()
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    manager.set("key", "old")
    manager.set("key", "new", level=CacheLevel.L2)
    assert not upper.exists("key")
    assert manager.get("key") == "new"


def test_network_codec_rejects_values_that_would_change_type_on_round_trip():
    cache = LocalTransport(CacheConfig())
    for value in ({1: "integer key"}, ("tuple",)):
        with pytest.raises(CacheError, match="JSON data"):
            cache._serialize(value)


def test_warming_totals_outlive_bounded_result_history():
    source = Mock(spec=WarmingDataSource)
    source.get_data.return_value = {"key": "value"}
    warmer = CacheWarmer(MemoryCache())
    warmer.set_data_source(source)
    for _ in range(1005):
        warmer.warm_cache(["key"])
    assert len(warmer._results) == 1000
    assert warmer.get_warming_stats()["total_warming_operations"] == 1005
    assert warmer.get_warming_stats()["total_success_count"] == 1005


def test_failed_invalidation_quarantines_layer_until_explicit_recovery():
    manager = CacheManager()
    upper, lower = MemoryCache(), MemoryCache()
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    manager.set("key", "old")
    with (
        patch.object(lower, "set", side_effect=CacheError("offline")),
        patch.object(lower, "delete", side_effect=CacheError("offline")),
    ):
        with pytest.raises(CacheError, match="offline"):
            manager.set("key", "new")
    # Connectivity is restored, but the stale entry must not become visible.
    assert lower.get("key") == "old"
    with pytest.raises(CacheMissError):
        manager.get("key")
    assert manager.health_check()["status"] == "degraded"
    lower.clear()
    manager.add_cache(CacheLevel.L2, lower)
    manager.set("key", "recovered")
    assert manager.get("key") == "recovered"


def test_oversized_promotion_does_not_block_lower_level_hit():
    upper = MemoryCache(CacheConfig(policy=CachePolicy(max_memory_bytes=128)))
    lower = MemoryCache()
    manager = CacheManager()
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    lower.set("large", "x" * 1000)
    assert manager.get("large") == "x" * 1000
    assert not upper.exists("large")


def test_promotion_serialization_failure_does_not_block_raw_cache_hit():
    upper = MemoryCache()
    lower = MemoryCache(CacheConfig(policy=CachePolicy(enable_serialization=False)))
    manager = CacheManager()
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    value = lambda: "local callable"
    lower.set("local", value)
    assert manager.get("local") is value
    assert not upper.exists("local")


@pytest.mark.parametrize("acknowledgement", [False, None])
def test_unacknowledged_remote_write_is_not_counted_as_success(acknowledgement):
    cache = LocalTransport(CacheConfig())
    with patch.object(cache, "_execute_command", return_value=acknowledgement):
        with pytest.raises(CacheError, match="acknowledge"):
            cache.set("key", "value")
    assert cache.get_stats().sets == 0


@pytest.mark.parametrize("ttl", [float("nan"), float("inf"), -1])
def test_invalid_remote_ttl_never_reaches_server(ttl):
    cache = LocalTransport(CacheConfig())
    with patch.object(cache, "_execute_command") as execute:
        with pytest.raises(CacheError, match="TTL"):
            cache.set("key", "value", ttl=ttl)
        execute.assert_not_called()


@pytest.mark.parametrize("ttl", [30 * 86400, 30 * 86400 + 1, 60 * 86400])
def test_memcached_ttl_boundary_preserves_requested_lifetime(ttl):
    with (
        patch("pymemcache.Client") as client,
        patch("time.time", return_value=1700000000),
    ):
        cache = MemcachedCache(CacheConfig())
        cache.set("key", "value", ttl=ttl)
        expected = ttl if ttl <= 30 * 86400 else 1700000000 + ttl
        assert client.return_value.set.call_args.kwargs["expire"] == expected
        cache.stop()


def test_remote_json_nesting_limit_applies_to_incoming_values():
    cache = LocalTransport(CacheConfig())
    with pytest.raises(CacheError, match="nesting"):
        cache._deserialize(b"[" * 102 + b"0" + b"]" * 102)


@pytest.mark.parametrize(
    "method,args",
    [
        ("delete", ("key",)),
        ("clear", ()),
        ("invalidate_by_tag", ("users",)),
        ("invalidate_by_pattern", ("k*",)),
    ],
)
def test_hierarchy_invalidation_failure_still_invalidates_other_layers(method, args):
    manager = CacheManager()
    upper, lower = MemoryCache(), MemoryCache()
    manager.add_cache(CacheLevel.L1, upper)
    manager.add_cache(CacheLevel.L2, lower)
    manager.set("key", "old", tags={"users"})
    with patch.object(upper, method, side_effect=CacheError("offline")):
        with pytest.raises(CacheError, match="offline"):
            getattr(manager, method)(*args)
    assert not lower.exists("key")
    with pytest.raises(CacheMissError):
        manager.get("key")
    assert manager.health_check()["status"] == "degraded"


def test_invalid_tags_do_not_replace_or_evict_existing_entries():
    cache = MemoryCache(CacheConfig(policy=CachePolicy(max_size=1)))
    cache.set("key", "original")
    with pytest.raises(TypeError):
        cache.set("key", "replacement", tags=[[]])
    assert cache.get("key") == "original"
    with pytest.raises(TypeError):
        cache.set("other", "replacement", tags=[[]])
    assert cache.get("key") == "original"


def test_warming_source_failure_counts_all_unprocessed_requested_keys():
    source = Mock(spec=WarmingDataSource)
    source.get_data.side_effect = RuntimeError("source unavailable")
    cache = MemoryCache()
    warmer = CacheWarmer(cache)
    warmer.set_data_source(source)
    result = warmer.warm_cache(["one", "two"])
    assert result.failure_count == 2
    assert result.success_count == 0
    assert cache.size() == 0
    assert warmer.get_warming_stats()["total_failure_count"] == 2
