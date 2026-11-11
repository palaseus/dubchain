"""Owned SQLite transactions and process-local advisory resource locks."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from enum import Enum
import math
from pathlib import Path
import sqlite3
import threading
import time
import uuid
import weakref

from .database import DatabaseError, IsolationLevel, SQLiteBackend


class IsolationError(DatabaseError):
    pass


class DeadlockError(IsolationError):
    pass


class TransactionConflictError(IsolationError):
    pass


class TransactionTimeoutError(IsolationError):
    pass


class TransactionState(Enum):
    ACTIVE = "active"
    COMMITTED = "committed"
    ABORTED = "aborted"
    BLOCKED = "blocked"
    WAITING = "waiting"


TransactionStatus = TransactionState


class LockType(Enum):
    SHARED = "shared"
    EXCLUSIVE = "exclusive"
    INTENT_SHARED = "intent_shared"
    INTENT_EXCLUSIVE = "intent_exclusive"
    SHARED_INTENT_EXCLUSIVE = "shared_intent_exclusive"


class LockMode(Enum):
    READ = "read"
    WRITE = "write"
    UPDATE = "update"


@dataclass
class Lock:
    lock_id: str
    transaction_id: str
    resource: str
    lock_type: LockType
    mode: LockMode
    acquired_at: float
    timeout: float = 30.0
    is_granted: bool = False
    waiting_transactions: set = field(default_factory=set)


@dataclass
class Transaction:
    transaction_id: str
    state: TransactionState
    isolation_level: IsolationLevel
    started_at: float
    timeout: float = 30.0
    read_set: set = field(default_factory=set)
    write_set: set = field(default_factory=set)
    locks: dict = field(default_factory=dict)
    waiting_for: str | None = None
    retry_count: int = 0
    max_retries: int = 3

    @property
    def status(self):
        return self.state


@dataclass
class DeadlockInfo:
    cycle: list
    transactions: list
    detected_at: float
    resolution_strategy: str = "abort_youngest"


@dataclass
class IsolationConfig:
    default_isolation_level: IsolationLevel = IsolationLevel.READ_COMMITTED
    lock_timeout: float = 30.0
    deadlock_detection_interval: float = 1.0
    max_transaction_age: float = 300.0
    max_concurrent_transactions: int = 1000

    def __post_init__(self):
        IsolationLevel(self.default_isolation_level)
        for value in (
            self.lock_timeout,
            self.deadlock_detection_interval,
            self.max_transaction_age,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Isolation timeouts must be finite and positive")
        if (
            type(self.max_concurrent_transactions) is not int
            or self.max_concurrent_transactions <= 0
        ):
            raise ValueError("Transaction limit must be a positive integer")


_COMPATIBLE = {
    LockType.SHARED: {LockType.SHARED, LockType.INTENT_SHARED},
    LockType.INTENT_SHARED: {
        LockType.SHARED,
        LockType.INTENT_SHARED,
        LockType.INTENT_EXCLUSIVE,
        LockType.SHARED_INTENT_EXCLUSIVE,
    },
    LockType.INTENT_EXCLUSIVE: {LockType.INTENT_SHARED, LockType.INTENT_EXCLUSIVE},
    LockType.SHARED_INTENT_EXCLUSIVE: {LockType.INTENT_SHARED},
    LockType.EXCLUSIVE: set(),
}


def _copy_lock(lock):
    return replace(lock, waiting_transactions=set(lock.waiting_transactions))


def _copy_transaction(transaction):
    return replace(
        transaction,
        read_set=set(transaction.read_set),
        write_set=set(transaction.write_set),
        locks={key: _copy_lock(lock) for key, lock in transaction.locks.items()},
    )


class LockManager:
    """Nonblocking acquisition with FIFO waiters and explicit owner release."""

    def __init__(self, config=None):
        self.config = config or IsolationConfig()
        self._locks = {}
        self._deadlines = {}
        self._lock = threading.RLock()

    def _process(self, resource):
        locks = self._locks.get(resource, [])
        now = time.monotonic()
        expired = [
            lock
            for lock in locks
            if not lock.is_granted and self._deadlines[lock.lock_id] <= now
        ]
        for lock in expired:
            locks.remove(lock)
            self._deadlines.pop(lock.lock_id, None)
        earlier = []
        for lock in locks:
            lock.waiting_transactions.clear()
            if lock.is_granted:
                continue
            blockers = [
                held
                for held in locks
                if held.is_granted
                and held.transaction_id != lock.transaction_id
                and held.lock_type not in _COMPATIBLE[lock.lock_type]
            ]
            blockers += [
                waiter
                for waiter in earlier
                if waiter.transaction_id != lock.transaction_id
            ]
            if blockers:
                for held in blockers:
                    held.waiting_transactions.add(lock.transaction_id)
                earlier.append(lock)
            else:
                lock.is_granted = True
                lock.acquired_at = time.time()
                self._deadlines.pop(lock.lock_id, None)
        if not locks:
            self._locks.pop(resource, None)

    def acquire_lock(
        self, transaction_id, resource, lock_type, mode=LockMode.READ, timeout=None
    ):
        timeout = self.config.lock_timeout if timeout is None else timeout
        if not transaction_id or not isinstance(resource, str) or not resource:
            raise IsolationError("Transaction and resource names are required")
        if not math.isfinite(timeout) or timeout <= 0:
            raise TransactionTimeoutError("Lock timeout must be finite and positive")
        lock_type, mode = LockType(lock_type), LockMode(mode)
        with self._lock:
            self._process(resource)
            for lock in self._locks.get(resource, []):
                if lock.transaction_id == transaction_id and (
                    lock.lock_type == lock_type
                    or (lock.is_granted and lock.lock_type == LockType.EXCLUSIVE)
                ):
                    return lock.is_granted
            lock = Lock(
                uuid.uuid4().hex,
                transaction_id,
                resource,
                lock_type,
                mode,
                time.time(),
                timeout,
            )
            self._locks.setdefault(resource, []).append(lock)
            self._deadlines[lock.lock_id] = time.monotonic() + timeout
            self._process(resource)
            return lock.is_granted

    def release_lock(self, transaction_id, resource):
        with self._lock:
            locks = self._locks.get(resource, [])
            owned = [lock for lock in locks if lock.transaction_id == transaction_id]
            for lock in owned:
                locks.remove(lock)
                self._deadlines.pop(lock.lock_id, None)
            self._process(resource)
            return bool(owned)

    def release_all_locks(self, transaction_id):
        with self._lock:
            return sum(
                self.release_lock(transaction_id, resource)
                for resource in list(self._locks)
            )

    def get_locks_for_transaction(self, transaction_id):
        with self._lock:
            for resource in list(self._locks):
                self._process(resource)
            return [
                _copy_lock(lock)
                for locks in self._locks.values()
                for lock in locks
                if lock.transaction_id == transaction_id
            ]

    def snapshot(self):
        with self._lock:
            for resource in list(self._locks):
                self._process(resource)
            return {
                resource: [_copy_lock(lock) for lock in locks]
                for resource, locks in self._locks.items()
            }

    def detect_deadlock(self, transactions):
        with self._lock:
            graph = defaultdict(set)
            for locks in self.snapshot().values():
                earlier = []
                for waiter in locks:
                    if waiter.is_granted:
                        continue
                    graph[waiter.transaction_id].update(
                        lock.transaction_id
                        for lock in locks
                        if lock.is_granted
                        and lock.transaction_id != waiter.transaction_id
                        and lock.lock_type not in _COMPATIBLE[waiter.lock_type]
                    )
                    graph[waiter.transaction_id].update(
                        lock.transaction_id
                        for lock in earlier
                        if lock.transaction_id != waiter.transaction_id
                    )
                    earlier.append(waiter)
            for transaction in transactions.values():
                if transaction.waiting_for:
                    graph[transaction.transaction_id].add(transaction.waiting_for)
            done, path = set(), []

            def visit(vertex):
                if vertex in path:
                    return path[path.index(vertex) :]
                if vertex in done:
                    return None
                path.append(vertex)
                for successor in sorted(graph.get(vertex, ())):
                    cycle = visit(successor)
                    if cycle:
                        return cycle
                path.pop()
                done.add(vertex)
                return None

            for vertex in sorted(graph):
                cycle = visit(vertex)
                if cycle:
                    return DeadlockInfo(
                        cycle,
                        [
                            _copy_transaction(transactions[key])
                            for key in cycle
                            if key in transactions
                        ],
                        time.time(),
                    )
            return None


class TransactionIsolation:
    """SQLite file-backed transactions, each owning a separate connection.

    Requested isolation levels are retained as labels; SQLite's own snapshot and
    serializable guarantees govern visibility. No shared-cache dirty reads or
    custom MVCC are enabled.
    """

    def __init__(self, backend, config=None):
        if (
            not isinstance(backend, SQLiteBackend)
            or str(backend.config.database_path) == ":memory:"
        ):
            raise IsolationError(
                "Transaction isolation requires a file-backed SQLiteBackend"
            )
        self.backend = backend
        self.config = config or IsolationConfig()
        self.lock_manager = LockManager(self.config)
        self._transactions = {}
        self._connections = {}
        self._deadlines = {}
        self._lock = threading.RLock()
        self._running = False
        self._stop_event = threading.Event()
        self._deadlock_detection_thread = None

    def begin_transaction(self, isolation_level=None, timeout=None):
        level = IsolationLevel(isolation_level or self.config.default_isolation_level)
        timeout = self.config.lock_timeout if timeout is None else timeout
        if not math.isfinite(timeout) or timeout <= 0:
            raise TransactionTimeoutError(
                "Transaction timeout must be finite and positive"
            )
        with self._lock:
            if len(self._transactions) >= self.config.max_concurrent_transactions:
                raise IsolationError("Transaction limit reached")
            with self.backend._lock:
                base = self.backend._require_connection()
                if base.in_transaction:
                    raise IsolationError(
                        "The supplied backend has an active caller transaction"
                    )
            config = replace(
                self.backend.config,
                database_path=str(Path(self.backend.config.database_path).resolve()),
            )
            owned = SQLiteBackend(config)
            try:
                owned._connection = sqlite3.connect(
                    Path(config.database_path).as_uri() + "?mode=rw",
                    uri=True,
                    isolation_level=None,
                    timeout=min(timeout, config.connection_timeout),
                    check_same_thread=False,
                )
                owned._connection.execute("PRAGMA foreign_keys=ON")
                owned._connection.execute("PRAGMA read_uncommitted=OFF")
                owned._connection.execute("BEGIN DEFERRED")
            except Exception as error:
                owned.disconnect()
                raise IsolationError(f"Cannot begin transaction: {error}") from error
            identifier = uuid.uuid4().hex
            self._transactions[identifier] = Transaction(
                identifier, TransactionState.ACTIVE, level, time.time(), timeout
            )
            self._connections[identifier] = owned
            self._deadlines[identifier] = time.monotonic() + min(
                timeout, self.config.max_transaction_age
            )
            return identifier

    def _require(self, identifier):
        if identifier not in self._transactions:
            raise IsolationError("Transaction does not exist")
        if time.monotonic() >= self._deadlines[identifier]:
            self._finish(identifier, False)
            raise TransactionTimeoutError(
                "Transaction deadline exceeded; changes rolled back"
            )
        return self._transactions[identifier]

    def _finish(self, identifier, commit):
        transaction = self._transactions[identifier]
        owned = self._connections[identifier]
        connection = owned._require_connection()
        try:
            connection.set_authorizer(None)
            connection.set_progress_handler(None, 0)
            if commit:
                connection.execute("PRAGMA busy_timeout=0")
                connection.commit()
                transaction.state = TransactionState.COMMITTED
            else:
                connection.rollback()
                transaction.state = TransactionState.ABORTED
        except sqlite3.Error as error:
            connection.rollback()
            transaction.state = TransactionState.ABORTED
            raise TransactionConflictError(
                f"Transaction commit failed and was rolled back: {error}"
            ) from error
        finally:
            owned.disconnect()
            self._connections.pop(identifier, None)
            self._transactions.pop(identifier, None)
            self._deadlines.pop(identifier, None)
            self.lock_manager.release_all_locks(identifier)
            self.backend.clear_cache()

    def commit_transaction(self, identifier):
        with self._lock:
            self._require(identifier)
            self._finish(identifier, True)

    def abort_transaction(self, identifier):
        with self._lock:
            if identifier not in self._transactions:
                raise IsolationError("Transaction does not exist")
            self._finish(identifier, False)

    def _query(self, identifier, resource, query, params, write):
        with self._lock:
            transaction = self._require(identifier)
            remaining = self._deadlines[identifier] - time.monotonic()
            lock_type = LockType.EXCLUSIVE if write else LockType.SHARED
            if not self.lock_manager.acquire_lock(
                identifier,
                resource,
                lock_type,
                LockMode.WRITE if write else LockMode.READ,
                timeout=remaining,
            ):
                transaction.state = TransactionState.WAITING
                raise TransactionConflictError(
                    "Resource lock is waiting; retry or abort the transaction"
                )
            transaction.state = TransactionState.ACTIVE
            owned = self._connections[identifier]
            connection = owned._require_connection()
            connection.execute("PRAGMA busy_timeout=0")
            connection.execute("PRAGMA query_only=" + ("OFF" if write else "ON"))

            def authorize(action, *args):
                if action in (
                    sqlite3.SQLITE_TRANSACTION,
                    sqlite3.SQLITE_SAVEPOINT,
                    sqlite3.SQLITE_ATTACH,
                    sqlite3.SQLITE_DETACH,
                    sqlite3.SQLITE_PRAGMA,
                ):
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            connection.set_authorizer(authorize)
            connection.set_progress_handler(
                lambda: int(time.monotonic() >= self._deadlines[identifier]), 1000
            )
            try:
                result = owned.execute_query(query, params)
                if time.monotonic() >= self._deadlines[identifier]:
                    raise TransactionTimeoutError("Transaction deadline exceeded")
                (transaction.write_set if write else transaction.read_set).add(resource)
                transaction.locks = {
                    lock.lock_id: lock
                    for lock in self.lock_manager.get_locks_for_transaction(identifier)
                }
                return result
            except BaseException as error:
                expired = time.monotonic() >= self._deadlines[identifier]
                self._finish(identifier, False)
                if not isinstance(error, Exception):
                    raise
                cause = error.__cause__ or error
                busy = (getattr(cause, "sqlite_errorcode", 0) & 255) in (
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_LOCKED,
                )
                kind = (
                    TransactionTimeoutError
                    if expired
                    else TransactionConflictError
                    if busy
                    else IsolationError
                )
                raise kind(
                    f"Transaction query failed and was rolled back: {error}"
                ) from error
            finally:
                if identifier in self._connections:
                    connection.set_authorizer(None)
                    connection.set_progress_handler(None, 0)
                    connection.execute("PRAGMA query_only=OFF")

    def read_with_isolation(self, identifier, resource, query, params=None):
        return self._query(identifier, resource, query, params, False)

    def write_with_isolation(self, identifier, resource, query, params=None):
        return self._query(identifier, resource, query, params, True)

    def get_transaction_info(self, identifier):
        with self._lock:
            transaction = self._transactions.get(identifier)
            return _copy_transaction(transaction) if transaction else None

    def get_active_transactions(self):
        with self._lock:
            return [
                _copy_transaction(transaction)
                for transaction in self._transactions.values()
            ]

    def get_lock_info(self):
        return self.lock_manager.snapshot()

    def _resolve_deadlock(self, deadlock):
        with self._lock:
            candidates = [
                self._transactions[identifier]
                for identifier in deadlock.cycle
                if identifier in self._transactions
            ]
            if candidates:
                victim = max(
                    candidates,
                    key=lambda transaction: (
                        transaction.started_at,
                        transaction.transaction_id,
                    ),
                )
                self._finish(victim.transaction_id, False)

    def start_deadlock_detection(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            reference, event, interval = (
                weakref.ref(self),
                self._stop_event,
                self.config.deadlock_detection_interval,
            )

            def detect():
                while not event.wait(interval):
                    manager = reference()
                    if manager is None:
                        break
                    with manager._lock:
                        for identifier in list(manager._transactions):
                            if time.monotonic() >= manager._deadlines[identifier]:
                                manager._finish(identifier, False)
                        deadlock = manager.lock_manager.detect_deadlock(
                            manager._transactions
                        )
                        if deadlock:
                            manager._resolve_deadlock(deadlock)
                    del manager

            self._deadlock_detection_thread = threading.Thread(
                target=detect, daemon=True
            )
            self._deadlock_detection_thread.start()

    def stop_deadlock_detection(self):
        self._running = False
        self._stop_event.set()
        thread = self._deadlock_detection_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2)

    def shutdown(self):
        self.stop_deadlock_detection()
        with self._lock:
            for identifier in list(self._transactions):
                self._finish(identifier, False)

    def __enter__(self):
        self.start_deadlock_detection()
        return self

    def __exit__(self, *_):
        self.shutdown()


__all__ = [
    "IsolationError",
    "DeadlockError",
    "TransactionConflictError",
    "TransactionTimeoutError",
    "IsolationLevel",
    "IsolationConfig",
    "TransactionState",
    "TransactionStatus",
    "LockType",
    "LockMode",
    "Lock",
    "Transaction",
    "DeadlockInfo",
    "LockManager",
    "TransactionIsolation",
]
