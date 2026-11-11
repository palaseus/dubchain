"""Real SQLite ownership, visibility, recovery and advisory lock invariants."""

import time
import pytest
from dubchain.storage.database import DatabaseConfig, SQLiteBackend
from dubchain.storage.isolation import (
    TransactionIsolation,
    IsolationConfig,
    IsolationError,
    TransactionConflictError,
    TransactionTimeoutError,
    LockManager,
    LockType,
)


@pytest.fixture
def setup(tmp_path):
    with SQLiteBackend(DatabaseConfig(database_path=str(tmp_path / "data.db"))) as db:
        db.execute_query("CREATE TABLE items (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute_query("INSERT INTO items VALUES (1, 'initial')")
        manager = TransactionIsolation(db)
        try:
            yield db, manager
        finally:
            manager.shutdown()


def read(db):
    return db.execute_query("SELECT value FROM items ORDER BY id").rows


def test_uncommitted_write_is_private_and_abort_restores(setup):
    db, manager = setup
    tx = manager.begin_transaction()
    manager.write_with_isolation(tx, "items", "UPDATE items SET value='pending'")
    assert read(db) == [{"value": "initial"}]
    manager.abort_transaction(tx)
    assert read(db) == [{"value": "initial"}]
    assert manager.get_lock_info() == {}


def test_commit_publishes_and_invalidates_base_cache(setup):
    db, manager = setup
    sql = "SELECT value FROM items ORDER BY id"
    db.execute_query(sql, cacheable=True)
    tx = manager.begin_transaction()
    manager.write_with_isolation(tx, "items", "UPDATE items SET value='committed'")
    manager.commit_transaction(tx)
    assert db.execute_query(sql, cacheable=True).rows == [{"value": "committed"}]
    assert manager.get_transaction_info(tx) is None


def test_sql_failure_rolls_back_prior_statements(setup):
    db, manager = setup
    tx = manager.begin_transaction()
    manager.write_with_isolation(tx, "items", "UPDATE items SET value='pending'")
    with pytest.raises(IsolationError):
        manager.write_with_isolation(tx, "items", "INVALID SQL")
    assert read(db) == [{"value": "initial"}]
    assert manager.get_active_transactions() == []


@pytest.mark.parametrize(
    "sql",
    [
        "COMMIT",
        "ROLLBACK",
        "PRAGMA query_only=OFF",
        'ATTACH DATABASE ":memory:" AS extra',
    ],
)
def test_sql_cannot_escape_owned_transaction(setup, sql):
    db, manager = setup
    tx = manager.begin_transaction()
    manager.write_with_isolation(tx, "items", "UPDATE items SET value='pending'")
    with pytest.raises(IsolationError):
        manager.write_with_isolation(tx, "items", sql)
    assert read(db) == [{"value": "initial"}]


def test_read_api_cannot_mutate_database(setup):
    db, manager = setup
    tx = manager.begin_transaction()
    with pytest.raises(IsolationError):
        manager.read_with_isolation(tx, "items", "DELETE FROM items")
    assert read(db) == [{"value": "initial"}]


def test_native_writer_conflict_fails_promptly_and_releases_state(setup):
    db, manager = setup
    one, two = manager.begin_transaction(), manager.begin_transaction()
    manager.write_with_isolation(
        one, "first_resource", "UPDATE items SET value='first'"
    )
    start = time.monotonic()
    with pytest.raises(TransactionConflictError):
        manager.write_with_isolation(
            two, "other_resource", "UPDATE items SET value='second'"
        )
    assert time.monotonic() - start < 1
    assert manager.get_transaction_info(two) is None
    manager.commit_transaction(one)
    assert read(db) == [{"value": "first"}]


def test_wal_reader_keeps_snapshot_then_restarts(setup):
    db, manager = setup
    tx = manager.begin_transaction()
    assert manager.read_with_isolation(tx, "items", "SELECT value FROM items").rows == [
        {"value": "initial"}
    ]
    db.execute_query("UPDATE items SET value='external'")
    assert manager.read_with_isolation(tx, "items", "SELECT value FROM items").rows == [
        {"value": "initial"}
    ]
    with pytest.raises(TransactionConflictError):
        manager.write_with_isolation(tx, "items", "UPDATE items SET value='stale'")
    assert read(db) == [{"value": "external"}]


def test_expired_transaction_rolls_back_on_commit(setup):
    db, manager = setup
    tx = manager.begin_transaction(timeout=0.02)
    manager.write_with_isolation(tx, "items", "UPDATE items SET value='expired'")
    time.sleep(0.03)
    with pytest.raises(TransactionTimeoutError):
        manager.commit_transaction(tx)
    assert read(db) == [{"value": "initial"}]
    assert manager.get_lock_info() == {}


def test_context_exit_aborts_remaining_transactions(setup):
    db, _ = setup
    with TransactionIsolation(db) as manager:
        tx = manager.begin_transaction()
        manager.write_with_isolation(tx, "items", "UPDATE items SET value='pending'")
    assert read(db) == [{"value": "initial"}]
    assert manager.get_active_transactions() == []
    assert not manager._deadlock_detection_thread.is_alive()


def test_deadlock_resolution_rolls_back_victim_database_writes(setup):
    db, manager = setup
    first, second = manager.begin_transaction(), manager.begin_transaction()
    manager.lock_manager.acquire_lock(first, "one", LockType.EXCLUSIVE)
    manager.write_with_isolation(second, "two", "UPDATE items SET value='victim'")
    assert not manager.lock_manager.acquire_lock(first, "two", LockType.EXCLUSIVE)
    assert not manager.lock_manager.acquire_lock(second, "one", LockType.EXCLUSIVE)
    cycle = manager.lock_manager.detect_deadlock(manager._transactions)
    assert set(cycle.cycle) == {first, second}
    manager._resolve_deadlock(cycle)
    assert manager.get_transaction_info(second) is None
    assert read(db) == [{"value": "initial"}]
    manager.abort_transaction(first)


def test_transaction_snapshots_cannot_mutate_coordinator(setup):
    _, manager = setup
    tx = manager.begin_transaction()
    manager.read_with_isolation(tx, "items", "SELECT * FROM items")
    info = manager.get_transaction_info(tx)
    info.read_set.clear()
    info.locks.clear()
    assert manager.get_transaction_info(tx).read_set == {"items"}
    assert manager.get_transaction_info(tx).locks


def test_reentrant_locks_and_upgrade_do_not_block_owner():
    locks = LockManager()
    assert locks.acquire_lock("owner", "table", LockType.SHARED)
    assert locks.acquire_lock("owner", "table", LockType.SHARED)
    assert len(locks.get_locks_for_transaction("owner")) == 1
    assert locks.acquire_lock("owner", "table", LockType.EXCLUSIVE)
    assert locks.acquire_lock("owner", "table", LockType.SHARED)
    assert not locks.release_lock("stranger", "table")
    assert locks.get_locks_for_transaction("owner")
    locks.release_all_locks("owner")
    assert locks.snapshot() == {}


def test_fifo_waiting_writer_cannot_be_starved_by_new_readers():
    locks = LockManager()
    assert locks.acquire_lock("reader", "table", LockType.SHARED)
    assert not locks.acquire_lock("writer", "table", LockType.EXCLUSIVE)
    assert not locks.acquire_lock("late_reader", "table", LockType.SHARED)
    locks.release_all_locks("reader")
    assert locks.get_locks_for_transaction("writer")[0].is_granted
    assert not locks.get_locks_for_transaction("late_reader")[0].is_granted
    locks.release_all_locks("writer")
    assert locks.get_locks_for_transaction("late_reader")[0].is_granted


def test_cancelled_waiter_is_not_granted_after_abort():
    locks = LockManager()
    locks.acquire_lock("owner", "table", LockType.EXCLUSIVE)
    locks.acquire_lock("cancelled", "table", LockType.EXCLUSIVE)
    locks.release_all_locks("cancelled")
    locks.release_all_locks("owner")
    assert locks.snapshot() == {}


def test_expired_waiter_removed_and_empty_resources_do_not_accumulate():
    locks = LockManager()
    locks.acquire_lock("owner", "table", LockType.EXCLUSIVE)
    locks.acquire_lock("expired", "table", LockType.EXCLUSIVE, timeout=0.01)
    time.sleep(0.02)
    assert locks.get_locks_for_transaction("expired") == []
    locks.release_all_locks("owner")
    for number in range(100):
        locks.acquire_lock("tx", str(number), LockType.SHARED)
        locks.release_all_locks("tx")
    assert locks.snapshot() == {} and locks._deadlines == {}


@pytest.mark.parametrize("first", list(LockType))
@pytest.mark.parametrize("second", list(LockType))
def test_lock_compatibility_is_symmetric(first, second):
    left, right = LockManager(), LockManager()
    left.acquire_lock("one", "resource", first)
    right.acquire_lock("one", "resource", second)
    assert left.acquire_lock("two", "resource", second) == right.acquire_lock(
        "two", "resource", first
    )


def test_transaction_capacity_and_memory_database_rejection(setup):
    db, _ = setup
    manager = TransactionIsolation(db, IsolationConfig(max_concurrent_transactions=1))
    try:
        manager.begin_transaction()
        with pytest.raises(IsolationError):
            manager.begin_transaction()
    finally:
        manager.shutdown()
    with SQLiteBackend(DatabaseConfig(database_path=":memory:")) as memory:
        with pytest.raises(IsolationError):
            TransactionIsolation(memory)


def test_sql_progress_deadline_rolls_back_pending_writes(setup):
    db, manager = setup
    tx = manager.begin_transaction(timeout=0.02)
    manager.write_with_isolation(tx, "items", "UPDATE items SET value='pending'")
    sql = "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM n WHERE x<100000000) SELECT SUM(x) FROM n"
    with pytest.raises(TransactionTimeoutError):
        manager.read_with_isolation(tx, "items", sql)
    assert read(db) == [{"value": "initial"}]
    assert manager.get_active_transactions() == []


def test_monitor_aborts_expired_write_and_stops_promptly(setup):
    db, _ = setup
    manager = TransactionIsolation(
        db, IsolationConfig(deadlock_detection_interval=0.01)
    )
    try:
        tx = manager.begin_transaction(timeout=0.03)
        manager.write_with_isolation(tx, "items", "UPDATE items SET value='pending'")
        manager.start_deadlock_detection()
        deadline = time.monotonic() + 2
        while (
            manager.get_transaction_info(tx) is not None and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        assert manager.get_transaction_info(tx) is None
        assert read(db) == [{"value": "initial"}]
    finally:
        start = time.monotonic()
        manager.shutdown()
        assert time.monotonic() - start < 1
