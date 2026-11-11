# Cache subsystem

The CPU cache is available in the base installation. Redis and Memcached adapters
require `python -m pip install -e ".[cache]"` and an independently configured server.

```python
from dubchain.cache import CacheConfig, CachePolicy, LRUCache

cache = LRUCache(CacheConfig(policy=CachePolicy(max_size=100, default_ttl=60)))
cache.set("user:1", {"name": "Alice"}, tags={"users"})
assert cache.get("user:1") == {"name": "Alice"}
cache.invalidate_by_tag("users")
cache.shutdown()
```

`CacheMissError` means no entry is available. `CacheExpiredError` is a subclass
used when the cache still knows an entry expired. Expiry bookkeeping is bounded,
so callers should catch `CacheMissError` rather than depend on permanent expiry
history. `MemoryCache` and LRU/LFU caches use fixed expiration deadlines;
`TTLCache` refreshes its sliding deadline when read. Promotion between local cache
levels preserves the original deadline and tags, even when the destination has
sliding expiration. Failed hierarchy writes invalidate partial copies to avoid
falling back to an older value. Direct writes to individual backend objects bypass
hierarchy coordination; use `CacheManager` for coordinated updates.
All hierarchy invalidations attempt every target, even when one fails.
If cleanup cannot reach a backend, that level is quarantined. Clear or replace
the backend before explicitly adding it to the hierarchy again; restored network
connectivity alone does not make potentially stale entries readable.

Memory-cache size accounting covers encoded values and keys, not process RSS.
In-memory serialization uses locally generated pickle bytes. These bytes are not
accepted from external storage. Network adapters use JSON data only, with string
object keys, finite numbers, payload size limits and bounded decompression. They
reject Python objects, pickle data and values that would silently change type.
With serialization disabled, network values must be bytes.

Redis uses namespace-scoped commands and cursor-based scanning. Server-side total
memory limits and eviction are administered on the Redis server. Tag metadata
updates are separate commands, so Redis tag invalidation is best effort under
network failures; it is not a security or consensus validation boundary.
Redis TTLs use whole seconds. Metadata namespaces beginning with `tag:` are
reserved and cannot be used as public keys.

Memcached does not enumerate namespace keys. `size`, `keys`, tag invalidation and
pattern invalidation therefore raise `CacheError` instead of returning fabricated
results. Clearing Memcached requires explicit `allow_flush_all=True` in its backend
configuration and a dedicated server because the server command flushes every
namespace. Relative TTLs longer than 30 days are converted to timestamps to
preserve the requested lifetime, as required by the
[Memcached protocol](https://docs.memcached.org/protocols/basic/).
Unacknowledged network writes raise `CacheError` and do not count as successful
sets. Unsupported clustering, automatic demotion, predictive warming and
background hierarchy-statistics scheduling are not implemented; hierarchy
statistics are computed on demand. Configuration fields retained for compatibility
do not enable these capabilities.

Analytics and warming keep bounded histories. `CacheAnalytics` monitoring starts
explicitly or through its context manager, and can be stopped immediately.
Warming uses only requested keys returned by the data source; missing records are
counted as failures. Warming timeout checks occur between synchronous data-source
calls, so a source must set its own I/O timeout. Database warming uses the SQLite
DB-API, validates identifiers and binds key values as parameters.

Run the cache checks with:

```bash
python -m pip install -e ".[dev,cache]"
python -m pytest tests/unit/test_cache*.py --timeout=30
```

The adapter tests validate client calls and serialization with mocked clients;
they do not establish a live Redis or Memcached deployment test.
