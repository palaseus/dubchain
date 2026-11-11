"""SQLite index lifecycle and explicit in-memory lookup indexes.

SQLite maintains persistent indexes when rows change. Standalone indexes manage
caller-supplied postings; the ordered implementation uses a sorted key list,
not a simulated database or a claim of a balanced Python B-tree.
"""

from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right, insort
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from enum import Enum
import math
import re
import sys
import threading
import time
import weakref

from .database import DatabaseError, SQLiteBackend


class IndexError(DatabaseError):
    """An index operation could not be completed."""


class IndexNotFoundError(IndexError):
    pass


class IndexType(Enum):
    B_TREE = "b_tree"
    HASH = "hash"
    FULL_TEXT = "full_text"
    COMPOSITE = "composite"
    PARTIAL = "partial"
    SPATIAL = "spatial"
    BITMAP = "bitmap"

    @classmethod
    def _missing_(cls, value):
        return {"btree": cls.B_TREE, "fulltext": cls.FULL_TEXT}.get(value)


class IndexStatus(Enum):
    BUILDING = "building"
    READY = "ready"
    MAINTENANCE = "maintenance"
    DROPPED = "dropped"
    ERROR = "error"


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise IndexError("Index, table and column names must be simple SQL identifiers")
    # SQLite can reinterpret unknown double-quoted identifiers as string
    # literals. Bracket quoting keeps missing column names an error.
    return "[" + value + "]"


@contextmanager
def _lifecycle_operation(backend):
    if not isinstance(backend, SQLiteBackend):
        yield
        return
    with backend._lock:
        connection = backend._require_connection()
        if connection.in_transaction:
            raise IndexError("Index lifecycle operations require no active transaction")
        yield


@dataclass(frozen=True)
class IndexConfig:
    name: str
    table: str
    columns: list[str] | tuple[str, ...]
    index_type: IndexType = IndexType.B_TREE
    unique: bool = False
    partial_condition: str | None = None

    def __post_init__(self):
        _identifier(self.name)
        _identifier(self.table)
        if not self.columns or isinstance(self.columns, str):
            raise IndexError("At least one index column is required")
        for column in self.columns:
            _identifier(column)
        if len(set(self.columns)) != len(self.columns):
            raise IndexError("Duplicate index columns")
        object.__setattr__(self, "columns", tuple(self.columns))
        try:
            object.__setattr__(self, "index_type", IndexType(self.index_type))
        except ValueError as exc:
            raise IndexError("Invalid index type") from exc
        if self.partial_condition is not None and not isinstance(
            self.partial_condition, str
        ):
            raise IndexError("A partial condition must be a SQL expression")
        if self.index_type == IndexType.PARTIAL and not self.partial_condition:
            raise IndexError("A partial index requires a condition")

    @property
    def table_name(self):
        return self.table


@dataclass
class IndexDefinition:
    """Legacy definition accepted by create_index; SQL predicates are trusted SQL."""

    name: str
    table_name: str
    columns: list[str]
    index_type: IndexType
    unique: bool = False
    partial_condition: str | None = None
    include_columns: list[str] = field(default_factory=list)
    options: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_config(self):
        if self.include_columns or self.options:
            raise IndexError(
                "Included columns and backend-specific options are unsupported"
            )
        return IndexConfig(
            self.name,
            self.table_name,
            self.columns,
            self.index_type,
            self.unique,
            self.partial_condition,
        )


@dataclass
class IndexManagerConfig:
    auto_maintenance: bool = True
    maintenance_interval: float = 3600
    rebuild_threshold: float = 0.1
    stats_update_interval: float = 1800
    max_indexes_per_table: int = 10
    enable_partial_indexes: bool = True
    enable_composite_indexes: bool = True

    def __post_init__(self):
        if any(
            not math.isfinite(value) or value <= 0
            for value in (self.maintenance_interval, self.stats_update_interval)
        ):
            raise ValueError("Index maintenance intervals must be finite and positive")
        if (
            type(self.max_indexes_per_table) is not int
            or self.max_indexes_per_table <= 0
        ):
            raise ValueError("Index count limit must be a positive integer")


@dataclass
class IndexStats:
    name: str
    table_name: str
    size_bytes: int | None = None
    row_count: int = 0
    distinct_values: int = 0
    selectivity: float = 0.0
    last_used: float | None = None
    usage_count: int = 0
    maintenance_count: int = 0

    @property
    def table(self):
        return self.table_name


class Index(ABC):
    def __init__(self, config):
        self.config = config
        self.name = config.name
        self.stats = IndexStats(config.name, config.table)
        self.status = IndexStatus.READY
        self.backend = None
        self._lock = threading.RLock()

    @abstractmethod
    def create(self, backend): ...

    @abstractmethod
    def drop(self, backend): ...

    @abstractmethod
    def rebuild(self, backend): ...

    @abstractmethod
    def analyze(self, backend): ...

    @abstractmethod
    def is_used_by_query(self, query): ...

    @abstractmethod
    def search(self, value): ...

    @abstractmethod
    def insert(self, key, value): ...

    @abstractmethod
    def delete(self, key): ...

    @abstractmethod
    def update(self, old_key, new_key, value): ...


class _LookupIndex(Index):
    ordered = False

    def __init__(self, config):
        super().__init__(config)
        if config.index_type not in {
            IndexType.B_TREE,
            IndexType.HASH,
            IndexType.COMPOSITE,
            IndexType.PARTIAL,
        }:
            raise IndexError("Unsupported lookup index type")
        self._postings = {}
        self._sorted_keys = []

    def _execute(self, backend, sql, params=None):
        try:
            return backend.execute_query(sql, params)
        except DatabaseError as exc:
            raise IndexError(f"Index {self.name}: {exc}") from exc

    def _create_sql(self):
        columns = ", ".join(_identifier(column) for column in self.config.columns)
        sql = f"CREATE {'UNIQUE ' if self.config.unique else ''}INDEX main.{_identifier(self.name)} ON {_identifier(self.config.table)} ({columns})"
        if self.config.partial_condition:
            sql += " WHERE " + self.config.partial_condition
        return sql

    def create(self, backend=None):
        backend = backend if backend is not None else self.backend
        with self._lock, _lifecycle_operation(backend):
            if backend is not None:
                columns = self._execute(
                    backend, f"PRAGMA main.table_info({_identifier(self.config.table)})"
                ).rows
                available = {column["name"].casefold() for column in columns}
                if not columns or any(
                    column.casefold() not in available for column in self.config.columns
                ):
                    raise IndexError("Index table or columns do not exist")
                self._execute(backend, self._create_sql())
                self.backend = backend
            elif self.config.partial_condition:
                raise IndexError("Partial predicates require a SQL backend")
            self.status = IndexStatus.READY

    def drop(self, backend=None):
        backend = backend if backend is not None else self.backend
        with self._lock, _lifecycle_operation(backend):
            if backend is not None:
                self._execute(backend, f"DROP INDEX main.{_identifier(self.name)}")
            self._postings.clear()
            self._sorted_keys.clear()
            self.status = IndexStatus.DROPPED

    def rebuild(self, backend=None):
        backend = backend if backend is not None else self.backend
        with self._lock, _lifecycle_operation(backend):
            if self.status == IndexStatus.DROPPED:
                raise IndexError("Index has been dropped")
            if backend is not None:
                self._execute(backend, f"REINDEX main.{_identifier(self.name)}")
            elif self.ordered:
                self._sorted_keys = sorted(self._postings)
            self.stats.maintenance_count += 1

    def _local_write(self):
        if self.backend is not None:
            raise IndexError(
                "SQLite maintains this index; write rows through the database backend"
            )
        if self.status == IndexStatus.DROPPED:
            raise IndexError("Index has been dropped")

    def _validate_key(self, key):
        try:
            hash(key)
            if self.ordered:
                bisect_left(self._sorted_keys, key)
        except (TypeError, ValueError) as exc:
            raise IndexError(
                "Index keys must be hashable and consistently ordered"
            ) from exc

    def insert(self, key, value):
        with self._lock:
            self._local_write()
            self._validate_key(key)
            if self.config.unique and key in self._postings:
                raise IndexError("Unique index already contains this key")
            if key not in self._postings:
                if self.ordered:
                    insort(self._sorted_keys, key)
                self._postings[key] = []
            self._postings[key].append(value)

    def delete(self, key):
        with self._lock:
            self._local_write()
            if key not in self._postings:
                return False
            del self._postings[key]
            if self.ordered:
                self._sorted_keys.remove(key)
            return True

    def update(self, old_key, new_key, value):
        with self._lock:
            self._local_write()
            self._validate_key(new_key)
            if old_key not in self._postings or value not in self._postings[old_key]:
                raise IndexNotFoundError("Posting to update does not exist")
            if new_key == old_key:
                return
            if self.config.unique and new_key in self._postings:
                raise IndexError("Unique index already contains the destination key")
            self.insert(new_key, value)
            self._postings[old_key].remove(value)
            if not self._postings[old_key]:
                self.delete(old_key)

    def search(self, value):
        with self._lock:
            if self.status == IndexStatus.DROPPED:
                raise IndexError("Index has been dropped")
            if self.backend is None:
                result = list(self._postings.get(value, ()))
            else:
                values = (
                    (value,)
                    if len(self.config.columns) == 1
                    else tuple(value)
                    if isinstance(value, (tuple, list))
                    else ()
                )
                if len(values) != len(self.config.columns):
                    raise IndexError("Lookup key does not match index columns")
                where = " AND ".join(
                    f"{_identifier(column)} IS ?" for column in self.config.columns
                )
                if self.config.partial_condition:
                    where += " AND (" + self.config.partial_condition + ")"
                result = self._execute(
                    self.backend,
                    f"SELECT * FROM main.{_identifier(self.config.table)} WHERE {where}",
                    values,
                ).rows
            self.stats.usage_count += 1
            self.stats.last_used = time.time()
            return result

    def analyze(self, backend=None):
        with self._lock:
            if self.status == IndexStatus.DROPPED:
                raise IndexError("Index has been dropped")
            backend = backend if backend is not None else self.backend
            if backend is None:
                rows = sum(len(values) for values in self._postings.values())
                distinct = len(self._postings)
                size = sys.getsizeof(self._postings) + sum(
                    sys.getsizeof(key) + sys.getsizeof(values)
                    for key, values in self._postings.items()
                )
            else:
                self._execute(backend, f"ANALYZE main.{_identifier(self.name)}")
                table = "main." + _identifier(self.config.table)
                condition = (
                    " WHERE " + self.config.partial_condition
                    if self.config.partial_condition
                    else ""
                )
                columns = ", ".join(
                    _identifier(column) for column in self.config.columns
                )
                counts = self._execute(
                    backend,
                    f"SELECT (SELECT COUNT(*) FROM {table}{condition}) AS row_count, "
                    f"(SELECT COUNT(*) FROM (SELECT DISTINCT {columns} FROM {table}{condition})) AS distinct_values",
                ).rows[0]
                rows, distinct = counts["row_count"], counts["distinct_values"]
                size = None
                if isinstance(backend, SQLiteBackend):
                    try:
                        size = backend.execute_query(
                            "SELECT SUM(pgsize) AS n FROM dbstat WHERE name = ?",
                            (self.name,),
                        ).rows[0]["n"]
                    except DatabaseError:
                        pass  # Some SQLite builds omit the dbstat virtual table.
            self.stats.row_count = rows
            self.stats.distinct_values = distinct
            self.stats.selectivity = distinct / rows if rows else 0.0
            self.stats.size_bytes = size
            return replace(self.stats)

    def is_used_by_query(self, query, params=None):
        if self.backend is None:
            return False
        rows = self._execute(self.backend, "EXPLAIN QUERY PLAN " + query, params).rows
        return any(
            re.search(
                r"\bINDEX " + re.escape(self.name) + r"(?:\s|$)", row.get("detail", "")
            )
            for row in rows
        )


class BTreeIndex(_LookupIndex):
    """Sorted in-memory postings, or a native SQLite B-tree when attached."""

    ordered = True

    def __init__(self, config):
        super().__init__(config)
        self._tree = self._postings

    def search_range(self, lower, upper):
        with self._lock:
            if self.status == IndexStatus.DROPPED:
                raise IndexError("Index has been dropped")
            if self.backend is not None:
                raise IndexError("Use SQL range predicates for a persistent index")
            start = bisect_left(self._sorted_keys, lower)
            stop = bisect_right(self._sorted_keys, upper)
            return [
                value
                for key in self._sorted_keys[start:stop]
                for value in self._postings[key]
            ]


class HashIndex(_LookupIndex):
    """Hash-based local equality lookups; SQLite uses its native B-tree storage."""

    def __init__(self, config):
        super().__init__(config)
        self._hash_table = self._postings


class IndexManager:
    def __init__(self, backend=None, config=None):
        if isinstance(backend, IndexManagerConfig):
            if config is not None:
                raise ValueError("Index manager configuration supplied twice")
            backend, config = None, backend
        self.backend = backend
        self.config = config or IndexManagerConfig()
        self._indexes = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self.maintenance_thread = None
        self.stats_thread = None
        self.running = False

    @property
    def indexes(self):
        with self._lock:
            return {name: index.config for name, index in self._indexes.items()}

    @property
    def index_stats(self):
        return self.get_index_stats()

    def create_index(self, config):
        if isinstance(config, IndexDefinition):
            config = config.to_config()
        if not isinstance(config, IndexConfig):
            raise IndexError("Expected an IndexConfig or IndexDefinition")
        with self._lock:
            if config.name in self._indexes:
                raise IndexError(f"Index {config.name} already exists")
            if (
                len(self.get_table_indexes(config.table))
                >= self.config.max_indexes_per_table
            ):
                raise IndexError("Table index limit reached")
            if (
                bool(config.partial_condition)
                and not self.config.enable_partial_indexes
            ):
                raise IndexError("Partial indexes are disabled")
            if (
                config.index_type == IndexType.COMPOSITE or len(config.columns) > 1
            ) and not self.config.enable_composite_indexes:
                raise IndexError("Composite indexes are disabled")
            if config.index_type not in {
                IndexType.B_TREE,
                IndexType.HASH,
                IndexType.COMPOSITE,
                IndexType.PARTIAL,
            }:
                raise IndexError(
                    f"Unsupported persistent index type: {config.index_type.value}"
                )
            index = (
                HashIndex(config)
                if config.index_type == IndexType.HASH
                else BTreeIndex(config)
            )
            index.create(self.backend)
            self._indexes[config.name] = index
            return index

    def get_index(self, name):
        with self._lock:
            try:
                return self._indexes[name]
            except KeyError as exc:
                raise IndexNotFoundError(f"Index {name} does not exist") from exc

    def load_index(self, config):
        """Attach an existing plain SQLite index after checking its definition."""
        if not isinstance(self.backend, SQLiteBackend) or config.partial_condition:
            raise IndexError("Loading requires a plain SQLite index")
        with self._lock, _lifecycle_operation(self.backend):
            if config.name in self._indexes:
                if self._indexes[config.name].config != config:
                    raise IndexError("Managed index definition differs")
                return self._indexes[config.name]
            if (
                len(self.get_table_indexes(config.table))
                >= self.config.max_indexes_per_table
            ):
                raise IndexError("Table index limit reached")
            if len(config.columns) > 1 and not self.config.enable_composite_indexes:
                raise IndexError("Composite indexes are disabled")
            definitions = self.backend.execute_query(
                "SELECT tbl_name FROM main.sqlite_schema WHERE type = 'index' AND name = ?",
                (config.name,),
            ).rows
            if not definitions:
                raise IndexNotFoundError(
                    f"Index {config.name} does not exist in SQLite"
                )
            columns = self.backend.execute_query(
                f"PRAGMA main.index_info({_identifier(config.name)})"
            ).rows
            metadata = self.backend.execute_query(
                f"PRAGMA main.index_list({_identifier(config.table)})"
            ).rows
            details = next(
                (row for row in metadata if row["name"] == config.name), None
            )
            if (
                definitions[0]["tbl_name"] != config.table
                or tuple(row["name"] for row in columns) != config.columns
                or details is None
                or bool(details["unique"]) != bool(config.unique)
                or details["partial"]
            ):
                raise IndexError("Existing SQLite index definition differs")
            if config.index_type not in {
                IndexType.B_TREE,
                IndexType.HASH,
                IndexType.COMPOSITE,
            }:
                raise IndexError("Unsupported loaded index type")
            index = (
                HashIndex(config)
                if config.index_type == IndexType.HASH
                else BTreeIndex(config)
            )
            index.backend = self.backend
            self._indexes[config.name] = index
            return index

    def drop_index(self, name):
        with self._lock:
            index = self.get_index(name)
            index.drop(self.backend)
            del self._indexes[name]
            return True

    def rebuild_index(self, name):
        with self._lock:
            self.get_index(name).rebuild(self.backend)
            return True

    def analyze_index(self, name):
        with self._lock:
            return self.get_index(name).analyze(self.backend)

    def list_indexes(self):
        with self._lock:
            return list(self._indexes)

    def get_table_indexes(self, table):
        with self._lock:
            return [
                index for index in self._indexes.values() if index.config.table == table
            ]

    def get_index_stats(self):
        with self._lock:
            return {name: replace(index.stats) for name, index in self._indexes.items()}

    def optimize_indexes(self):
        result = {"rebuilt": [], "analyzed": [], "dropped": [], "errors": []}
        with self._lock:
            for name in self._indexes:
                try:
                    self.analyze_index(name)
                    result["analyzed"].append(name)
                except IndexError as exc:
                    result["errors"].append(str(exc))
        # Selectivity and unobserved usage do not justify destructive index drops.
        return result

    def create_default_indexes(self):
        if not isinstance(self.backend, SQLiteBackend):
            raise IndexError("Default schema indexes require SQLiteBackend")
        definitions = [
            ("idx_blocks_height", "blocks", "height"),
            ("idx_blocks_timestamp", "blocks", "timestamp"),
            ("idx_transactions_block_hash", "transactions", "block_hash"),
            ("idx_transactions_type", "transactions", "transaction_type"),
            ("idx_utxos_recipient", "utxos", "recipient_address"),
            ("idx_utxos_spent", "utxos", "is_spent"),
            ("idx_contracts_creator", "smart_contracts", "creator"),
            ("idx_contracts_active", "smart_contracts", "is_active"),
        ]
        with self._lock:
            for name, table, column in definitions:
                if name not in self._indexes:
                    config = IndexConfig(name, table, [column])
                    try:
                        self.load_index(config)
                    except IndexNotFoundError:
                        self.create_index(config)

    def start(self):
        with self._lock:
            if self.running:
                return
            self.running = True
            self._stop_event.clear()
            if not self.config.auto_maintenance:
                return
            ref, event = weakref.ref(self), self._stop_event
            interval = min(
                self.config.maintenance_interval, self.config.stats_update_interval
            )

            def maintain():
                while not event.wait(interval):
                    manager = ref()
                    if manager is None:
                        break
                    manager.optimize_indexes()
                    del manager

            self.maintenance_thread = threading.Thread(target=maintain, daemon=True)
            self.maintenance_thread.start()

    def stop(self):
        self.running = False
        self._stop_event.set()
        thread = self.maintenance_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()

    def get_index_recommendations(self, table_name, query_patterns):
        """Conservative single-column suggestions, never executed automatically."""
        _identifier(table_name)
        counts = defaultdict(int)
        for query in query_patterns:
            match = re.search(
                r"\bWHERE\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|<|>)", query, re.I
            )
            if match:
                counts[match[1]] += 1
        existing = {
            tuple(index.config.columns) for index in self.get_table_indexes(table_name)
        }
        return [
            IndexDefinition(
                f"idx_{table_name}_{column}", table_name, [column], IndexType.B_TREE
            )
            for column, count in counts.items()
            if count > 5 and (column,) not in existing
        ]


class FullTextIndexManager:
    """Explicit local inverted index with AND semantics and consistent tokenization."""

    def __init__(self, index_manager):
        self.index_manager = index_manager
        self.fulltext_indexes = {}
        self._lock = threading.RLock()

    @staticmethod
    def _tokens(text):
        return re.findall(r"[^\W_]+", text.casefold())

    def create_fulltext_index(self, table_name, column_name, content):
        inverted = defaultdict(set)
        for document, text in enumerate(content):
            for word in self._tokens(text):
                inverted[word].add(document)
        with self._lock:
            self.fulltext_indexes.setdefault(table_name, {})[column_name] = dict(
                inverted
            )
        return True

    def search(self, table_name, column_name, query):
        terms = self._tokens(query)
        if not terms:
            return []
        with self._lock:
            inverted = self.fulltext_indexes.get(table_name, {}).get(column_name, {})
            return sorted(
                set.intersection(*(set(inverted.get(term, ())) for term in terms))
            )


class CompositeIndexManager:
    def __init__(self, index_manager):
        self.index_manager = index_manager

    def create_composite_index(self, table_name, columns, column_order=None):
        order = columns if column_order is None else column_order
        if len(order) != len(columns) or set(order) != set(columns):
            raise IndexError(
                "Column order must be a permutation of the indexed columns"
            )
        self.index_manager.create_index(
            IndexConfig(
                f"composite_{table_name}_{'_'.join(columns)}",
                table_name,
                order,
                IndexType.COMPOSITE,
            )
        )
        return True

    def optimize_composite_index(self, table_name, query_patterns):
        # Multi-column order needs actual query plans, not token-frequency guesses.
        return []


__all__ = [
    "Index",
    "IndexError",
    "IndexNotFoundError",
    "BTreeIndex",
    "HashIndex",
    "IndexConfig",
    "IndexDefinition",
    "IndexManagerConfig",
    "IndexStats",
    "IndexType",
    "IndexStatus",
    "IndexManager",
    "FullTextIndexManager",
    "CompositeIndexManager",
]
