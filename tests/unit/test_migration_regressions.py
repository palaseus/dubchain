"""Real SQLite recovery and migration ordering regressions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import pytest
from dubchain.storage.database import DatabaseConfig, SQLiteBackend
from dubchain.storage.migrations import (
    Migration,
    MigrationManager,
    MigrationExecutor,
    MigrationError,
    MigrationConflictError,
    MigrationStatus,
)


@pytest.fixture
def backend(tmp_path):
    with SQLiteBackend(DatabaseConfig(database_path=str(tmp_path / "db.sqlite"))) as db:
        yield db


def migration(version="1", **changes):
    return replace(
        Migration(
            version,
            "create_items",
            "items",
            "CREATE TABLE items (value TEXT);",
            "DROP TABLE items;",
        ),
        **changes,
    )


def tables(db):
    return {
        row["name"]
        for row in db.execute_query(
            "SELECT name FROM main.sqlite_schema WHERE type='table'"
        ).rows
    }


def test_partial_ddl_failure_rolls_back_and_records_failure(backend, tmp_path):
    manager = MigrationManager(backend, tmp_path / "migrations")
    manager.register_migration(
        migration(
            up_sql="CREATE TABLE items (value TEXT); INSERT INTO absent VALUES (1);"
        )
    )
    with pytest.raises(MigrationError):
        manager.migrate()
    assert "items" not in tables(backend)
    assert manager.get_migration_status("1") == MigrationStatus.FAILED
    manager._migrations["1"] = migration()
    manager.migrate()
    assert "items" in tables(backend)
    assert manager.get_migration_status("1") == MigrationStatus.COMPLETED


def test_restart_is_idempotent_and_checks_content(backend, tmp_path):
    first = MigrationManager(backend, tmp_path)
    first.register_migration(migration())
    first.migrate()
    second = MigrationManager(backend, tmp_path)
    second.register_migration(migration())
    second.migrate()
    assert second.get_current_version() == "1"
    second._migrations["1"].up_sql += "SELECT 2;"
    with pytest.raises(MigrationConflictError):
        second.migrate()


def test_failed_validation_rolls_back_schema(backend):
    executor = MigrationExecutor(backend)
    with pytest.raises(MigrationError):
        executor.execute_migration(
            migration(validate_up=lambda db: False, callback_revision="v1")
        )
    assert "items" not in tables(backend)


@pytest.mark.parametrize("sql", ["COMMIT;", "ROLLBACK;", "PRAGMA writable_schema=ON;"])
def test_scripts_cannot_escape_transaction(backend, sql):
    executor = MigrationExecutor(backend)
    with pytest.raises(MigrationError):
        executor.execute_migration(
            migration(up_sql="CREATE TABLE items (value TEXT);" + sql)
        )
    assert "items" not in tables(backend)


def test_splitter_preserves_trigger_and_literal_semicolons(backend):
    sql = """CREATE TABLE items (value TEXT); CREATE TABLE audit (value TEXT);
    CREATE TRIGGER log_insert AFTER INSERT ON items BEGIN
      INSERT INTO audit VALUES ('a;b'); INSERT INTO audit VALUES (new.value);
    END; INSERT INTO items VALUES ('c;d');"""
    MigrationExecutor(backend).execute_migration(migration(up_sql=sql))
    assert backend.execute_query("SELECT value FROM audit").rows == [
        {"value": "a;b"},
        {"value": "c;d"},
    ]


def test_numeric_order_and_rollback_retains_target(backend, tmp_path):
    manager = MigrationManager(backend, tmp_path)
    for version in ["10", "2", "1"]:
        manager.register_migration(
            Migration(
                version,
                "step",
                "",
                f"CREATE TABLE t{version} (id INTEGER);",
                f"DROP TABLE t{version};",
            )
        )
    assert [m.version for m in manager.create_migration_plan().migrations] == [
        "1",
        "2",
        "10",
    ]
    manager.migrate()
    manager.rollback("1")
    assert (
        "t1" in tables(backend)
        and "t2" not in tables(backend)
        and "t10" not in tables(backend)
    )
    assert manager.get_current_version() == "1"


def test_failed_reverse_preserves_completed_state(backend, tmp_path):
    manager = MigrationManager(backend, tmp_path)
    manager.register_migration(
        migration(down_sql="DROP TABLE items; SELECT * FROM absent;")
    )
    manager.migrate()
    with pytest.raises(MigrationError):
        manager.rollback(None)
    assert "items" in tables(backend)
    assert manager.get_migration_status("1") == MigrationStatus.COMPLETED


def test_two_connections_apply_once(backend, tmp_path):
    other = SQLiteBackend(backend.config)
    other.connect()
    try:
        managers = [
            MigrationManager(db, tmp_path / str(i))
            for i, db in enumerate([backend, other])
        ]
        for manager in managers:
            manager.register_migration(migration())
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert all(pool.map(lambda manager: manager.migrate(), managers))
        assert "items" in tables(backend)
    finally:
        other.disconnect()


def test_file_loader_does_not_execute_python(backend, tmp_path):
    manager = MigrationManager(backend, tmp_path / "migrations")
    marker = tmp_path / "executed"
    (manager.migrations_dir / "bad.py").write_text(
        f"open({str(marker)!r}, 'w').write('bad')"
    )
    with pytest.raises(MigrationError):
        manager.load_migrations()
    assert not marker.exists()
