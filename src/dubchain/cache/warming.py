"""Populate caches from explicit data sources without inventing missing values."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
import re
import time
import threading


class WarmingStrategy(Enum):
    MANUAL = "manual"
    FREQUENCY = "frequency"
    PREDICTIVE = "predictive"


@dataclass
class WarmingConfig:
    strategy: WarmingStrategy = WarmingStrategy.MANUAL
    enabled: bool = True
    warming_batch_size: int = 100
    warming_timeout: float = 5.0

    def __post_init__(self):
        if self.warming_batch_size <= 0 or self.warming_timeout <= 0:
            raise ValueError("Warming batch size and timeout must be positive")


@dataclass
class WarmingResult:
    strategy: WarmingStrategy
    keys_warmed: int = 0
    success_count: int = 0
    failure_count: int = 0
    duration: float = 0.0
    errors: list = field(default_factory=list)


class WarmingDataSource(ABC):
    @abstractmethod
    def get_data(self, keys): ...

    @abstractmethod
    def get_frequent_keys(self, limit): ...

    @abstractmethod
    def get_related_keys(self, key, limit): ...


class DatabaseWarmingDataSource(WarmingDataSource):
    """SQLite DB-API data source; identifiers are validated, values parameterized."""

    def __init__(self, connection, table, key_column, value_column):
        for identifier in (table, key_column, value_column):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", identifier):
                raise ValueError("Invalid database identifier")
        self.connection, self.table = connection, table
        self.key_column, self.value_column = key_column, value_column

    def get_data(self, keys):
        if not keys:
            return {}
        cursor = self.connection.cursor()
        try:
            placeholders = ",".join("?" for _ in keys)
            cursor.execute(
                f'SELECT "{self.key_column}", "{self.value_column}" FROM "{self.table}" WHERE "{self.key_column}" IN ({placeholders})',
                tuple(keys),
            )
            return dict(cursor.fetchall())
        finally:
            cursor.close()

    def get_frequent_keys(self, limit):
        # Without access-frequency data use deterministic key order, not random estimates.
        cursor = self.connection.cursor()
        try:
            cursor.execute(
                f'SELECT "{self.key_column}" FROM "{self.table}" ORDER BY "{self.key_column}" LIMIT ?',
                (limit,),
            )
            return [row[0] for row in cursor.fetchall()]
        finally:
            cursor.close()

    def get_related_keys(self, key, limit):
        return []  # A schema-specific relationship query must be supplied by a subclass.


class FileWarmingDataSource(WarmingDataSource):
    def __init__(self, filename, key_field="key", value_field="value"):
        self.filename = Path(filename)
        self.key_field, self.value_field = key_field, value_field

    def _data(self):
        records = json.loads(self.filename.read_text())
        return {record[self.key_field]: record[self.value_field] for record in records}

    def get_data(self, keys):
        data = self._data()
        return {key: data[key] for key in keys if key in data}

    def get_frequent_keys(self, limit):
        return list(self._data())[:limit]

    def get_related_keys(self, key, limit):
        prefix = str(key).partition(":")[0] + ":"
        return [
            candidate
            for candidate in self._data()
            if candidate != key and str(candidate).startswith(prefix)
        ][:limit]


class CacheWarmer:
    def __init__(self, cache_backend, config=None):
        self.cache_backend = cache_backend
        self.config = config or WarmingConfig()
        self.data_source = None
        self._running = False
        self._results = []
        self._lock = threading.RLock()
        self._totals = {"operations": 0, "warmed": 0, "successes": 0, "failures": 0}

    def set_data_source(self, source):
        self.data_source = source

    def warm_cache(self, keys=None):
        start = time.monotonic()
        result = WarmingResult(self.config.strategy)
        if not self.config.enabled or self.data_source is None:
            result.errors.append("Warming is disabled or no data source is configured")
        else:
            requested = []
            try:
                requested = list(
                    dict.fromkeys(
                        keys
                        if keys is not None
                        else self.data_source.get_frequent_keys(
                            self.config.warming_batch_size
                        )
                    )
                )
                for offset in range(0, len(requested), self.config.warming_batch_size):
                    batch = requested[offset : offset + self.config.warming_batch_size]
                    if time.monotonic() - start >= self.config.warming_timeout:
                        result.failure_count += len(requested) - offset
                        result.errors.append("Warming timeout reached")
                        break
                    data = self.data_source.get_data(batch)
                    for key in batch:
                        if key not in data:
                            result.failure_count += 1
                            continue
                        try:
                            self.cache_backend.set(key, data[key])
                            result.success_count += 1
                            result.keys_warmed += 1
                        except Exception as exc:
                            result.failure_count += 1
                            result.errors.append(str(exc))
            except Exception as exc:
                result.errors.append(str(exc))
                result.failure_count += max(
                    0, len(requested) - result.success_count - result.failure_count
                )
        result.duration = time.monotonic() - start
        with self._lock:
            self._results.append(result)
            self._results[:] = self._results[-1000:]
            self._totals["operations"] += 1
            self._totals["warmed"] += result.keys_warmed
            self._totals["successes"] += result.success_count
            self._totals["failures"] += result.failure_count
        return result

    def warm_related_keys(self, key, limit=10):
        return self.warm_cache(
            self.data_source.get_related_keys(key, limit) if self.data_source else []
        )

    def get_warming_stats(self):
        with self._lock:
            totals = self._totals.copy()
        successes = totals["successes"]
        failures = totals["failures"]
        return {
            "total_warming_operations": totals["operations"],
            "total_keys_warmed": totals["warmed"],
            "total_success_count": successes,
            "total_failure_count": failures,
            "success_rate": successes / (successes + failures)
            if successes + failures
            else 0.0,
        }

    def get_warming_recommendations(self):
        return ["Configure a warming data source."] if self.data_source is None else []

    def __enter__(self):
        self._running = True
        return self

    def __exit__(self, *_):
        self._running = False
