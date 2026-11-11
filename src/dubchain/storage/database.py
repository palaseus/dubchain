"""Database backend implementation for DubChain.

This module provides the core database functionality including connection management,
query execution, transaction handling, and data persistence.
"""

import logging
import math
import pickle
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..cache import (
    CacheConfig,
    CacheFullError,
    CacheMissError,
    CachePolicy,
    MemoryCache,
)


class DatabaseError(Exception):
    """Base exception for database operations."""

    pass


class ConnectionError(DatabaseError):
    """Database connection error."""

    pass


class QueryError(DatabaseError):
    """Database query error."""

    pass


class TransactionError(DatabaseError):
    """Database transaction error."""

    pass


class IsolationLevel(Enum):
    """Database transaction isolation levels."""

    READ_UNCOMMITTED = "read_uncommitted"
    READ_COMMITTED = "read_committed"
    REPEATABLE_READ = "repeatable_read"
    SERIALIZABLE = "serializable"


@dataclass
class DatabaseConfig:
    """Database configuration."""

    # Connection settings
    database_path: str = "dubchain.db"
    connection_timeout: float = 30.0
    max_connections: int = 10
    isolation_level: IsolationLevel = IsolationLevel.READ_COMMITTED

    # Performance settings
    cache_size: int = 2000  # SQLite pages
    synchronous: str = "NORMAL"  # OFF, NORMAL, FULL
    journal_mode: str = "WAL"  # DELETE, TRUNCATE, PERSIST, MEMORY, WAL, OFF
    temp_store: str = "MEMORY"  # DEFAULT, FILE, MEMORY

    # Backup settings
    auto_backup: bool = True
    backup_interval: int = 3600  # seconds
    max_backups: int = 10

    # Monitoring
    enable_profiling: bool = False
    slow_query_threshold: float = 1.0  # seconds
    enable_metrics: bool = True
    query_cache_max_entries: int = 128
    query_cache_max_bytes: int = 8 * 1024 * 1024

    def __post_init__(self):
        for name, choices in {
            "synchronous": {"OFF", "NORMAL", "FULL", "EXTRA"},
            "journal_mode": {"DELETE", "TRUNCATE", "PERSIST", "MEMORY", "WAL", "OFF"},
            "temp_store": {"DEFAULT", "FILE", "MEMORY"},
        }.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"Invalid SQLite {name}")
        for name in (
            "cache_size",
            "max_connections",
            "query_cache_max_entries",
            "query_cache_max_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.connection_timeout) or self.connection_timeout <= 0:
            raise ValueError("Connection timeout must be finite and positive")
        if not isinstance(self.isolation_level, IsolationLevel):
            raise ValueError("Invalid isolation level")


@dataclass
class QueryResult:
    """Database query result."""

    rows: List[Dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    execution_time: float = 0.0
    query_plan: Optional[str] = None
    cache_hit: bool = False


@dataclass
class DatabaseStats:
    """Database statistics."""

    total_queries: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    slow_queries: int = 0
    total_execution_time: float = 0.0
    average_execution_time: float = 0.0
    active_connections: int = 0
    database_size: int = 0
    last_backup: Optional[float] = None


class DatabaseBackend(ABC):
    """Abstract database backend interface."""

    @abstractmethod
    def connect(self) -> None:
        """Establish database connection."""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Close database connection."""
        pass

    @abstractmethod
    def execute_query(
        self, query: str, params: Optional[Dict[str, Any]] = None
    ) -> QueryResult:
        """Execute a database query."""
        pass

    @abstractmethod
    def execute_transaction(
        self, queries: List[Tuple[str, Optional[Dict[str, Any]]]]
    ) -> List[QueryResult]:
        """Execute multiple queries in a transaction."""
        pass

    @abstractmethod
    def get_stats(self) -> DatabaseStats:
        """Get database statistics."""
        pass


class SQLiteBackend(DatabaseBackend):
    """SQLite database backend implementation."""

    def __init__(self, config: DatabaseConfig):
        self.config = config
        self._connection: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()
        self._stats = DatabaseStats()
        self._query_cache = MemoryCache(
            CacheConfig(
                policy=CachePolicy(
                    max_size=config.query_cache_max_entries,
                    max_memory_bytes=config.query_cache_max_bytes,
                )
            )
        )
        self._cache_data_version = None
        self._logger = logging.getLogger(__name__)

        # Ensure database directory exists
        db_path = Path(config.database_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> None:
        """Establish SQLite database connection."""
        with self._lock:
            if self._connection is not None:
                return

            try:
                self._connection = sqlite3.connect(
                    self.config.database_path,
                    timeout=self.config.connection_timeout,
                    isolation_level=None,  # We'll handle transactions manually
                    check_same_thread=False,  # Every operation holds our RLock.
                )

                # Configure SQLite settings
                self._configure_sqlite()

                # Create tables if they don't exist
                self._create_tables()

                self._logger.info(
                    f"Connected to SQLite database: {self.config.database_path}"
                )

            except sqlite3.Error as e:
                if self._connection is not None:
                    self._connection.close()
                self._connection = None
                raise ConnectionError(f"Failed to connect to database: {e}")

    def disconnect(self) -> None:
        """Close SQLite database connection."""
        with self._lock:
            if self._connection is not None:
                try:
                    self._connection.close()
                    self._connection = None
                    self.clear_cache()
                    self._cache_data_version = None
                    self._logger.info("Disconnected from SQLite database")
                except sqlite3.Error as e:
                    self._logger.error(f"Error closing database connection: {e}")

    def _configure_sqlite(self) -> None:
        """Configure SQLite performance settings."""
        if self._connection is None:
            return

        pragmas = [
            f"PRAGMA cache_size = {self.config.cache_size}",
            f"PRAGMA synchronous = {self.config.synchronous}",
            f"PRAGMA temp_store = {self.config.temp_store}",
            f"PRAGMA journal_mode = {self.config.journal_mode}",
            f"PRAGMA read_uncommitted = {int(self.config.isolation_level == IsolationLevel.READ_UNCOMMITTED)}",
            "PRAGMA foreign_keys = ON",
            "PRAGMA optimize",
        ]

        for pragma in pragmas:
            self._connection.execute(pragma)

    def _create_tables(self) -> None:
        """Create database tables."""
        if self._connection is None:
            return

        tables = [
            # Blocks table
            """
            CREATE TABLE IF NOT EXISTS blocks (
                hash TEXT PRIMARY KEY,
                height INTEGER UNIQUE NOT NULL,
                previous_hash TEXT,
                merkle_root TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                difficulty INTEGER NOT NULL,
                nonce INTEGER NOT NULL,
                version INTEGER NOT NULL,
                gas_limit INTEGER NOT NULL,
                gas_used INTEGER NOT NULL,
                extra_data BLOB,
                size INTEGER NOT NULL,
                created_at REAL NOT NULL
            )
            """,
            # Transactions table
            """
            CREATE TABLE IF NOT EXISTS transactions (
                hash TEXT PRIMARY KEY,
                block_hash TEXT,
                block_height INTEGER,
                transaction_type TEXT NOT NULL,
                inputs TEXT NOT NULL,  -- JSON
                outputs TEXT NOT NULL,  -- JSON
                signature TEXT,
                size INTEGER NOT NULL,
                fee INTEGER NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY (block_hash) REFERENCES blocks(hash)
            )
            """,
            # UTXOs table
            """
            CREATE TABLE IF NOT EXISTS utxos (
                tx_hash TEXT NOT NULL,
                output_index INTEGER NOT NULL,
                amount INTEGER NOT NULL,
                recipient_address TEXT NOT NULL,
                is_spent BOOLEAN DEFAULT FALSE,
                spent_by_tx TEXT,
                spent_at REAL,
                created_at REAL NOT NULL,
                PRIMARY KEY (tx_hash, output_index),
                FOREIGN KEY (spent_by_tx) REFERENCES transactions(hash)
            )
            """,
            # Smart contracts table
            """
            CREATE TABLE IF NOT EXISTS smart_contracts (
                address TEXT PRIMARY KEY,
                bytecode TEXT NOT NULL,
                abi TEXT,  -- JSON
                creator TEXT NOT NULL,
                creation_tx TEXT NOT NULL,
                block_height INTEGER NOT NULL,
                gas_limit INTEGER NOT NULL,
                is_active BOOLEAN DEFAULT TRUE,
                created_at REAL NOT NULL,
                FOREIGN KEY (creation_tx) REFERENCES transactions(hash)
            )
            """,
            # Contract state table
            """
            CREATE TABLE IF NOT EXISTS contract_state (
                contract_address TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (contract_address, key),
                FOREIGN KEY (contract_address) REFERENCES smart_contracts(address)
            )
            """,
            # Indexes for performance
            """
            CREATE INDEX IF NOT EXISTS idx_blocks_height ON blocks(height)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_blocks_timestamp ON blocks(timestamp)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_transactions_block_hash ON transactions(block_hash)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_transactions_type ON transactions(transaction_type)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_utxos_recipient ON utxos(recipient_address)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_utxos_spent ON utxos(is_spent)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_contracts_creator ON smart_contracts(creator)
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_contracts_active ON smart_contracts(is_active)
            """,
        ]

        for table_sql in tables:
            self._connection.execute(table_sql)

        self._connection.commit()

    def _require_connection(self):
        if self._connection is None:
            raise ConnectionError("Database not connected")
        return self._connection

    def _cache_key(self, query, params):
        if isinstance(params, dict):
            if not all(isinstance(key, str) for key in params):
                return None
            parameters = tuple(sorted(params.items()))
            values = [value for _, value in parameters]
        elif params is None:
            parameters, values = None, []
        elif isinstance(params, (tuple, list)):
            parameters, values = tuple(params), params
        else:
            return None
        if any(
            type(value) not in (str, bytes, int, float, bool, type(None))
            for value in values
        ):
            return None
        return pickle.dumps((query, parameters), protocol=5).hex()

    def _execute_statement(self, query, params=None):
        connection = self._require_connection()
        start = time.perf_counter()
        cursor = connection.cursor()
        try:
            cursor.execute(query, params if params is not None else ())
            columns = (
                [item[0] for item in cursor.description] if cursor.description else []
            )
            rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
            duration = time.perf_counter() - start
            result = QueryResult(
                rows=rows,
                row_count=cursor.rowcount if cursor.rowcount >= 0 else len(rows),
                execution_time=duration,
            )
        finally:
            cursor.close()
        if self.config.enable_metrics:
            self._stats.cache_misses += 1
            self._stats.total_queries += 1
            self._stats.total_execution_time += duration
            self._stats.average_execution_time = (
                self._stats.total_execution_time / self._stats.total_queries
            )
            if duration > self.config.slow_query_threshold:
                self._stats.slow_queries += 1
        return result

    def _data_version(self, connection):
        versions = []
        for _, schema, _ in connection.execute("PRAGMA database_list"):
            quoted = '"' + schema.replace('"', '""') + '"'
            version = connection.execute(f"PRAGMA {quoted}.data_version").fetchone()[0]
            versions.append((schema, version))
        return (tuple(versions), connection.total_changes)

    def execute_query(self, query, params=None, *, cacheable=False) -> QueryResult:
        """Execute one statement. Opt in to caching only deterministic SELECTs.

        Cache entries are private snapshots, bounded in count and encoded bytes.
        External commits invalidate entries through SQLite's data_version pragma.
        """
        with self._lock:
            connection = self._require_connection()
            key = None
            try:
                if (
                    cacheable
                    and query.lstrip().upper().startswith("SELECT")
                    and not connection.in_transaction
                ):
                    version = self._data_version(connection)
                    if version != self._cache_data_version:
                        self.clear_cache()
                        self._cache_data_version = version
                    key = self._cache_key(query, params)
                    if key is not None:
                        try:
                            result = self._query_cache.get(key)
                        except CacheMissError:
                            pass
                        else:
                            result.cache_hit = True
                            if self.config.enable_metrics:
                                self._stats.cache_hits += 1
                                self._stats.total_queries += 1
                                self._stats.average_execution_time = (
                                    self._stats.total_execution_time
                                    / self._stats.total_queries
                                )
                            return result
                else:
                    # Statements may write, change connection state or invoke user
                    # functions. Avoid guessing at their effects from SQL text.
                    self.clear_cache()
                result = self._execute_statement(query, params)
                if key is not None and version == self._data_version(connection):
                    try:
                        self._query_cache.set(key, result)
                    except CacheFullError:
                        pass  # Oversized results still belong to the caller.
                return result
            except sqlite3.Error as exc:
                self.clear_cache()
                raise QueryError(f"Query execution failed: {exc}") from exc

    def execute_transaction(self, queries) -> List[QueryResult]:
        """Run a batch atomically, using a savepoint inside an existing transaction."""
        with self._lock:
            connection = self._require_connection()
            nested = connection.in_transaction
            savepoint = "dubchain_batch"
            self.clear_cache()
            begun = False
            try:
                connection.execute(
                    f"SAVEPOINT {savepoint}" if nested else "BEGIN TRANSACTION"
                )
                begun = True

                def authorize(action, *args):
                    if action in (sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT):
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK

                # Batch members must not commit or roll back the enclosing batch.
                connection.set_authorizer(authorize)
                try:
                    results = [
                        self._execute_statement(query, params)
                        for query, params in queries
                    ]
                finally:
                    connection.set_authorizer(None)
                connection.execute(
                    f"RELEASE SAVEPOINT {savepoint}" if nested else "COMMIT"
                )
                return results
            except BaseException as exc:
                connection.set_authorizer(None)
                if begun and connection.in_transaction:
                    try:
                        if nested:
                            connection.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                            connection.execute(f"RELEASE SAVEPOINT {savepoint}")
                        else:
                            connection.rollback()
                    except sqlite3.Error:
                        self._logger.exception("Database rollback failed")
                if isinstance(exc, sqlite3.Error):
                    raise TransactionError(f"Transaction failed: {exc}") from exc
                raise
            finally:
                self.clear_cache()

    def get_stats(self) -> DatabaseStats:
        """Get database statistics."""
        with self._lock:
            stats = DatabaseStats(
                total_queries=self._stats.total_queries,
                cache_hits=self._stats.cache_hits,
                cache_misses=self._stats.cache_misses,
                slow_queries=self._stats.slow_queries,
                total_execution_time=self._stats.total_execution_time,
                average_execution_time=self._stats.average_execution_time,
                active_connections=1 if self._connection else 0,
                database_size=self._get_database_size(),
                last_backup=self._stats.last_backup,
            )

            return stats

    def _get_database_size(self) -> int:
        """Get database file size."""
        try:
            db_path = Path(self.config.database_path)
            if db_path.exists():
                return db_path.stat().st_size
        except OSError:
            pass
        return 0

    def clear_cache(self) -> None:
        """Clear query cache."""
        with self._lock:
            self._query_cache.clear()

    def optimize(self) -> None:
        """Optimize database performance."""
        with self._lock:
            connection = self._require_connection()
            if connection.in_transaction:
                raise TransactionError("Cannot optimize inside a transaction")
            try:
                connection.execute("PRAGMA optimize")
                connection.execute("VACUUM")
            except sqlite3.Error as exc:
                raise DatabaseError(f"Database optimization failed: {exc}") from exc
            self.clear_cache()

    def backup(self, backup_path: str) -> None:
        """Create database backup."""
        with self._lock:
            connection = self._require_connection()
            if connection.in_transaction:
                raise TransactionError("Cannot back up an active transaction")
            backup_file = Path(backup_path)
            source = Path(self.config.database_path)
            if (
                str(backup_path) == ":memory:"
                or backup_file.resolve() == source.resolve()
                or (
                    backup_file.exists()
                    and source.exists()
                    and backup_file.samefile(source)
                )
            ):
                raise DatabaseError("Backup destination must be a separate file")
            backup_file.parent.mkdir(parents=True, exist_ok=True)
            backup_conn = None
            try:
                backup_conn = sqlite3.connect(str(backup_file))
                connection.backup(backup_conn)
                self._stats.last_backup = time.time()
            except sqlite3.Error as exc:
                raise DatabaseError(f"Backup failed: {exc}") from exc
            finally:
                if backup_conn is not None:
                    backup_conn.close()

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()


class DatabaseManager:
    """Database manager for handling multiple database operations."""

    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.backend = SQLiteBackend(config)
        self._logger = logging.getLogger(__name__)

    def initialize(self) -> None:
        """Initialize database manager."""
        self.backend.connect()
        self._logger.info("Database manager initialized")

    def shutdown(self) -> None:
        """Shutdown database manager."""
        self.backend.disconnect()
        self._logger.info("Database manager shutdown")

    def get_backend(self) -> DatabaseBackend:
        """Get database backend."""
        return self.backend

    def __enter__(self):
        """Context manager entry."""
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
