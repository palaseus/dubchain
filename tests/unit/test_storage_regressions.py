"""Storage invariants exercised against real SQLite files and local indexes."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import sqlite3
import time

import pytest

from dubchain.storage.database import (
    ConnectionError,
    DatabaseConfig,
    DatabaseError,
    QueryError,
    SQLiteBackend,
    TransactionError,
)
from dubchain.storage.indexing import (
    BTreeIndex,
    HashIndex,
    FullTextIndexManager,
    IndexConfig,
    IndexError,
    IndexManager,
    IndexManagerConfig,
    IndexType,
)


@pytest.fixture
def database(tmp_path):
    with SQLiteBackend(
        DatabaseConfig(database_path=str(tmp_path / "data.db"))
    ) as backend:
        backend.execute_query(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT, active INTEGER DEFAULT 1)"
        )
        backend.execute_query("INSERT INTO items VALUES (1, 'original', 1)")
        yield backend


def labels(database, **kwargs):
    return database.execute_query("SELECT label FROM items ORDER BY id", **kwargs)


def test_transaction_commit_invalidates_cached_rows(database):
    assert labels(database, cacheable=True).rows == [{"label": "original"}]
    assert labels(database, cacheable=True).cache_hit
    database.execute_transaction([("UPDATE items SET label = 'updated'", None)])
    assert labels(database, cacheable=True).rows == [{"label": "updated"}]


def test_failed_batch_preserves_rows_and_discards_uncommitted_cache(database):
    labels(database, cacheable=True)
    with pytest.raises(TransactionError):
        database.execute_transaction(
            [
                ("UPDATE items SET label = 'wrong'", None),
                ("SELECT * FROM absent_table", None),
            ]
        )
    assert labels(database, cacheable=True).rows == [{"label": "original"}]
    assert not database._connection.in_transaction


def test_python_error_while_consuming_batch_rolls_back(database):
    def statements():
        yield ("UPDATE items SET label = 'wrong'", None)
        raise RuntimeError("producer failed")

    with pytest.raises(RuntimeError, match="producer failed"):
        database.execute_transaction(statements())
    assert labels(database).rows == [{"label": "original"}]


def test_nested_batch_failure_preserves_outer_transaction(database):
    database.execute_query("BEGIN")
    database.execute_query("UPDATE items SET label = 'outer'")
    with pytest.raises(TransactionError):
        database.execute_transaction(
            [
                ("UPDATE items SET label = 'inner'", None),
                ("INVALID SQL", None),
            ]
        )
    assert database._connection.in_transaction
    assert labels(database).rows == [{"label": "outer"}]
    database.execute_transaction([("INSERT INTO items VALUES (2, ?, 1)", ("nested",))])
    database.execute_query("ROLLBACK")
    assert labels(database).rows == [{"label": "original"}]


@pytest.mark.parametrize(
    "control", ["COMMIT", "ROLLBACK", "BEGIN", "SAVEPOINT escape", "-- comment\nCOMMIT"]
)
def test_batch_members_cannot_escape_atomic_transaction(database, control):
    with pytest.raises(TransactionError):
        database.execute_transaction(
            [("UPDATE items SET label = 'wrong'", None), (control, None)]
        )
    assert labels(database).rows == [{"label": "original"}]


def test_cached_result_is_independent_of_returned_rows_and_flags(database):
    first = labels(database, cacheable=True)
    first.rows[0]["label"] = "caller changed it"
    first.rows.clear()
    second = labels(database, cacheable=True)
    assert second.rows == [{"label": "original"}]
    assert second.cache_hit and not first.cache_hit
    second.rows[0]["label"] = "another change"
    assert labels(database, cacheable=True).rows == [{"label": "original"}]


def test_default_queries_execute_nondeterministic_functions_each_time(database):
    calls = []

    def next_value():
        calls.append(1)
        return len(calls)

    database._connection.create_function("next_value", 0, next_value)
    assert database.execute_query("SELECT next_value() AS n").rows == [{"n": 1}]
    assert database.execute_query("SELECT next_value() AS n").rows == [{"n": 2}]


def test_external_commit_invalidates_cache(database):
    labels(database, cacheable=True)
    with sqlite3.connect(database.config.database_path) as other:
        other.execute("UPDATE items SET label = 'other connection'")
    assert labels(database, cacheable=True).rows == [{"label": "other connection"}]


def test_external_attached_database_commit_invalidates_cache(database, tmp_path):
    attached = str(tmp_path / "attached.db")
    database.execute_query("ATTACH DATABASE ? AS attached", (attached,))
    database.execute_query("CREATE TABLE attached.values_table (value INTEGER)")
    database.execute_query("INSERT INTO attached.values_table VALUES (1)")
    sql = "SELECT value FROM attached.values_table"
    assert database.execute_query(sql, cacheable=True).rows == [{"value": 1}]
    with sqlite3.connect(attached) as other:
        other.execute("UPDATE values_table SET value = 2")
    assert database.execute_query(sql, cacheable=True).rows == [{"value": 2}]


def test_reconnect_does_not_return_cache_from_previous_connection(database):
    labels(database, cacheable=True)
    database.disconnect()
    with sqlite3.connect(database.config.database_path) as other:
        other.execute("UPDATE items SET label = 'reopened'")
    database.connect()
    assert labels(database, cacheable=True).rows == [{"label": "reopened"}]


def test_query_cache_has_count_and_byte_limits(tmp_path):
    with SQLiteBackend(
        DatabaseConfig(
            database_path=str(tmp_path / "bounded.db"),
            query_cache_max_entries=2,
            query_cache_max_bytes=512,
        )
    ) as backend:
        for number in range(20):
            backend.execute_query("SELECT ? AS n", (number,), cacheable=True)
        assert backend._query_cache.size() <= 2
        assert backend._query_cache.memory_usage() <= 512
        result = backend.execute_query(
            "SELECT ? AS data", ("x" * 1000,), cacheable=True
        )
        assert result.rows == [{"data": "x" * 1000}]
        assert backend._query_cache.memory_usage() <= 512


def test_dml_row_count_reports_affected_rows(database):
    assert database.execute_query("UPDATE items SET active = 0").row_count == 1
    assert database.execute_query("DELETE FROM items WHERE id = 99").row_count == 0


def test_shared_backend_serializes_cross_thread_transaction_batches(database):
    database.execute_query("CREATE TABLE counter (value INTEGER)")
    database.execute_query("INSERT INTO counter VALUES (0)")

    def increment(_):
        return database.execute_transaction(
            [
                ("UPDATE counter SET value = value + 1", None),
                ("SELECT value FROM counter", None),
            ]
        )[1].rows[0]["value"]

    with ThreadPoolExecutor(max_workers=8) as executor:
        values = list(executor.map(increment, range(80)))
    assert sorted(values) == list(range(1, 81))
    assert database.execute_query("SELECT value FROM counter").rows == [{"value": 80}]


def test_failed_connection_configuration_can_be_retried(tmp_path, monkeypatch):
    backend = SQLiteBackend(DatabaseConfig(database_path=str(tmp_path / "retry.db")))
    with monkeypatch.context() as changes:

        def fail():
            raise sqlite3.OperationalError("configuration failed")

        changes.setattr(backend, "_configure_sqlite", fail)
        with pytest.raises(ConnectionError):
            backend.connect()
        assert backend._connection is None
    with backend:
        assert backend.execute_query("SELECT 1").rows == [{"1": 1}]


def test_journal_mode_configuration_is_respected(tmp_path):
    with SQLiteBackend(
        DatabaseConfig(database_path=str(tmp_path / "delete.db"), journal_mode="DELETE")
    ) as backend:
        assert (
            backend.execute_query("PRAGMA journal_mode").rows[0]["journal_mode"]
            == "delete"
        )


def test_backup_rejects_source_file_and_active_transaction(database, tmp_path):
    with pytest.raises(DatabaseError, match="separate file"):
        database.backup(database.config.database_path)
    database.execute_query("BEGIN")
    with pytest.raises(TransactionError):
        database.backup(str(tmp_path / "unsafe-backup.db"))
    database.execute_query("ROLLBACK")
    target = tmp_path / "backup.db"
    database.backup(str(target))
    with sqlite3.connect(target) as restored:
        assert restored.execute("SELECT label FROM items").fetchall() == [("original",)]
    assert database.get_stats().last_backup is not None


def test_native_index_persists_and_tracks_table_writes(database):
    config = IndexConfig("items_label", "items", ["label"], unique=True)
    manager = IndexManager(database)
    index = manager.create_index(config)
    assert index.is_used_by_query("SELECT * FROM items WHERE label = ?", ("original",))
    database.execute_query("UPDATE items SET label = 'changed'")
    assert index.search("original") == []
    assert index.search("changed")[0]["id"] == 1
    with pytest.raises(QueryError):
        database.execute_query("INSERT INTO items VALUES (2, 'changed', 1)")
    with pytest.raises(IndexError, match="write rows"):
        index.insert("manual", "posting")
    database.disconnect()
    database.connect()
    reopened = IndexManager(database).load_index(config)
    assert reopened.search("changed")[0]["id"] == 1
    manager.drop_index("items_label")
    assert (
        database.execute_query(
            "SELECT name FROM sqlite_schema WHERE name = 'items_label'"
        ).rows
        == []
    )


@pytest.mark.parametrize(
    "table,columns", [("missing", ["label"]), ("items", ["missing"])]
)
def test_missing_table_or_column_cannot_create_phantom_index(database, table, columns):
    manager = IndexManager(database)
    with pytest.raises(IndexError, match="do not exist"):
        manager.create_index(IndexConfig("bad_index", table, columns))
    assert manager.list_indexes() == []
    assert (
        database.execute_query(
            "SELECT name FROM sqlite_schema WHERE name = 'bad_index'"
        ).rows
        == []
    )


def test_failed_unique_index_creation_is_not_registered(database):
    database.execute_query("INSERT INTO items VALUES (2, 'original', 1)")
    manager = IndexManager(database)
    with pytest.raises(IndexError):
        manager.create_index(
            IndexConfig("unique_label", "items", ["label"], unique=True)
        )
    assert manager.list_indexes() == []
    assert labels(database).row_count == 2


def test_actual_index_statistics_and_rebuild_preserve_data(database):
    database.execute_query("INSERT INTO items VALUES (2, 'original', 1)")
    manager = IndexManager(database)
    index = manager.create_index(IndexConfig("items_label", "items", ["label"]))
    index.search("original")
    first = manager.analyze_index("items_label")
    assert (first.row_count, first.distinct_values, first.selectivity) == (2, 1, 0.5)
    assert first.usage_count == 1 and first.last_used is not None
    manager.rebuild_index("items_label")
    assert len(index.search("original")) == 2
    second = manager.analyze_index("items_label")
    assert second.maintenance_count == 1 and second.row_count == 2
    assert first.maintenance_count == 0  # Statistics are snapshots.


def test_partial_composite_index_limits_lookups_and_stats(database):
    database.execute_query("INSERT INTO items VALUES (2, 'original', 0)")
    manager = IndexManager(database)
    index = manager.create_index(
        IndexConfig(
            "active_label",
            "items",
            ["label", "active"],
            index_type=IndexType.PARTIAL,
            partial_condition="active = 1",
        )
    )
    assert index.search(("original", 1))[0]["id"] == 1
    assert index.search(("original", 0)) == []
    assert manager.analyze_index("active_label").row_count == 1
    with pytest.raises(IndexError, match="columns"):
        index.search("ab")


def test_default_indexes_are_adopted_without_duplicates_across_managers(database):
    before = database.execute_query(
        "SELECT COUNT(*) AS n FROM sqlite_schema WHERE type = 'index'"
    ).rows
    for _ in range(2):
        manager = IndexManager(database)
        manager.create_default_indexes()
        manager.create_default_indexes()
        assert len(manager.list_indexes()) == 8
    after = database.execute_query(
        "SELECT COUNT(*) AS n FROM sqlite_schema WHERE type = 'index'"
    ).rows
    assert after == before


def test_loading_existing_index_rejects_different_definition(database):
    IndexManager(database).create_index(IndexConfig("items_label", "items", ["label"]))
    with pytest.raises(IndexError, match="differs"):
        IndexManager(database).load_index(IndexConfig("items_label", "items", ["id"]))


@pytest.mark.parametrize("field", ["name", "table", "columns"])
def test_index_identifiers_cannot_inject_sql(field):
    arguments = dict(name="valid", table="items", columns=["label"])
    arguments[field] = (
        ["label); DROP TABLE items; --"]
        if field == "columns"
        else "x; DROP TABLE items"
    )
    with pytest.raises(IndexError, match="identifiers"):
        IndexConfig(**arguments)


def test_index_config_owns_an_immutable_column_snapshot():
    columns = ["label"]
    config = IndexConfig("items_label", "items", columns)
    columns.append("active")
    assert config.columns == ("label",)
    with pytest.raises(FrozenInstanceError):
        config.name = "different"


@pytest.mark.parametrize("index_type", [BTreeIndex, HashIndex])
def test_local_unique_update_failure_preserves_both_postings(index_type):
    index = index_type(IndexConfig("local", "items", ["label"], unique=True))
    index.insert("one", "first")
    index.insert("two", "second")
    with pytest.raises(IndexError):
        index.update("one", "two", "first")
    assert index.search("one") == ["first"]
    assert index.search("two") == ["second"]


@pytest.mark.parametrize("index_type", [BTreeIndex, HashIndex])
def test_local_posting_update_does_not_delete_other_values(index_type):
    index = index_type(IndexConfig("local", "items", ["label"]))
    index.insert("one", "first")
    index.insert("one", "second")
    index.update("one", "two", "first")
    assert index.search("one") == ["second"]
    assert index.search("two") == ["first"]
    index.rebuild()
    assert index.search("one") == ["second"]


def test_ordered_range_lookup_and_rejected_mixed_key_are_consistent():
    index = BTreeIndex(IndexConfig("local", "items", ["id"]))
    for key in [4, 1, 3, 2]:
        index.insert(key, str(key))
    assert index.search_range(2, 3) == ["2", "3"]
    with pytest.raises(IndexError):
        index.insert("incomparable", "bad")
    assert index.search_range(1, 4) == ["1", "2", "3", "4"]


def test_fulltext_unknown_term_makes_conjunction_empty():
    manager = FullTextIndexManager(IndexManager())
    manager.create_fulltext_index("docs", "body", ["Alpha, beta beta", "alpha gamma"])
    assert manager.search("docs", "body", "ALPHA beta!") == [0]
    assert manager.search("docs", "body", "beta absent") == []
    assert manager.search("docs", "body", "absent beta") == []


def test_index_monitoring_stops_without_waiting_for_interval(database):
    manager = IndexManager(database, IndexManagerConfig(maintenance_interval=3600))
    manager.start()
    start = time.monotonic()
    manager.stop()
    assert time.monotonic() - start < 1
    assert not manager.maintenance_thread.is_alive()


@pytest.mark.parametrize(
    "index_type", [IndexType.FULL_TEXT, IndexType.SPATIAL, IndexType.BITMAP]
)
def test_unsupported_index_types_cannot_report_creation_success(database, index_type):
    manager = IndexManager(database)
    with pytest.raises(IndexError, match="Unsupported"):
        manager.create_index(IndexConfig("unsupported", "items", ["id"], index_type))
    assert manager.list_indexes() == []


def test_partial_policy_cannot_be_bypassed_with_btree_type(database):
    manager = IndexManager(database, IndexManagerConfig(enable_partial_indexes=False))
    with pytest.raises(IndexError, match="Partial indexes are disabled"):
        manager.create_index(
            IndexConfig("partial", "items", ["id"], partial_condition="active = 1")
        )


def test_persistent_index_uses_main_table_when_temp_table_shadows_it(database):
    database.execute_query("CREATE TEMP TABLE items (other TEXT)")
    manager = IndexManager(database)
    index = manager.create_index(IndexConfig("main_items_label", "items", ["label"]))
    assert index.search("original")[0]["id"] == 1
    assert manager.analyze_index("main_items_label").row_count == 1


@pytest.mark.parametrize("operation", ["create", "drop", "load", "rebuild"])
def test_index_lifecycle_rejects_caller_transaction_without_registry_changes(
    database, operation
):
    config = IndexConfig("items_label", "items", ["label"])
    manager = IndexManager(database)
    manager.create_index(config)
    database.execute_query("BEGIN")
    try:
        with pytest.raises(IndexError, match="active transaction"):
            if operation == "create":
                manager.create_index(IndexConfig("other_index", "items", ["id"]))
            elif operation == "drop":
                manager.drop_index(config.name)
            elif operation == "load":
                IndexManager(database).load_index(config)
            else:
                manager.rebuild_index(config.name)
    finally:
        database.execute_query("ROLLBACK")
    assert manager.list_indexes() == ["items_label"]
    assert manager.get_index("items_label").search("original")[0]["id"] == 1
