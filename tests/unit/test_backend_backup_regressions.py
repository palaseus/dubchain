"""Verified backend snapshots, authenticated recovery and persistence failures."""

import json
from pathlib import Path
import sqlite3
import time
from unittest.mock import patch

from cryptography.fernet import Fernet
import pytest
from dubchain.storage import DatabaseConfig, SQLiteBackend
from dubchain.storage.backup import (
    BackupConfig,
    BackupManager,
    BackupError,
    BackupCorruptionError,
    BackupEncryptor,
    BackupCompressor,
    BackupStatus,
    BackupType,
    RecoveryError,
)


@pytest.fixture
def database(tmp_path):
    with SQLiteBackend(DatabaseConfig(database_path=str(tmp_path / "live.db"))) as db:
        db.execute_query("CREATE TABLE items (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute_query("INSERT INTO items VALUES (1, 'original')")
        yield db


def config(tmp_path, **kwargs):
    return BackupConfig(
        backup_directory=str(tmp_path / "backups"), auto_cleanup=False, **kwargs
    )


def value(db):
    return db.execute_query("SELECT value FROM items").rows[0]["value"]


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("encrypted", [False, True])
def test_snapshot_restart_restore_and_cached_reads(
    database, tmp_path, compressed, encrypted
):
    key = Fernet.generate_key().decode() if encrypted else None
    settings = config(
        tmp_path, compression=compressed, encryption=encrypted, encryption_key=key
    )
    manager = BackupManager(database, settings)
    info = manager.create_backup()
    assert info.status == BackupStatus.COMPLETED and info.is_recoverable
    assert manager.verify_backup(info.backup_id)
    database.execute_query("UPDATE items SET value='newer'")
    sql = "SELECT value FROM items"
    database.execute_query(sql, cacheable=True)
    restarted = BackupManager(database, settings)
    assert restarted.restore_backup(info.backup_id)
    assert database.execute_query(sql, cacheable=True).rows == [{"value": "original"}]
    assert (
        key is None or key not in (manager.backup_dir / "backup_index.json").read_text()
    )


def test_corrupted_payload_cannot_replace_current_database(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    info = manager.create_backup()
    database.execute_query("UPDATE items SET value='keep'")
    Path(info.backup_path).write_bytes(b"corrupted")
    with pytest.raises(BackupCorruptionError):
        manager.restore_backup(info.backup_id)
    assert value(database) == "keep"


def test_wrong_key_cannot_replace_current_database(database, tmp_path):
    manager = BackupManager(
        database,
        config(
            tmp_path, encryption=True, encryption_key=Fernet.generate_key().decode()
        ),
    )
    info = manager.create_backup()
    database.execute_query("UPDATE items SET value='keep'")
    wrong = BackupManager(
        database,
        config(
            tmp_path, encryption=True, encryption_key=Fernet.generate_key().decode()
        ),
    )
    with pytest.raises(BackupError):
        wrong.restore_backup(info.backup_id)
    assert value(database) == "keep"


def test_encryption_policy_rejects_plaintext_downgrade(database, tmp_path):
    plain = BackupManager(database, config(tmp_path, encryption=False))
    info = plain.create_backup()
    protected = BackupManager(
        database,
        config(
            tmp_path, encryption=True, encryption_key=Fernet.generate_key().decode()
        ),
    )
    with pytest.raises(RecoveryError, match="plaintext"):
        protected.restore_backup(info.backup_id)


def test_missing_encryption_key_fails_at_construction(database, tmp_path):
    with pytest.raises(BackupError, match="encryption_key"):
        BackupManager(database, config(tmp_path, encryption=True))


def test_failed_index_save_preserves_previous_backup_and_removes_new_artifacts(
    database, tmp_path
):
    manager = BackupManager(database, config(tmp_path))
    previous = manager.create_backup()
    before = {path.name for path in manager.backup_dir.iterdir()}
    old_index = (manager.backup_dir / "backup_index.json").read_bytes()
    with patch.object(
        manager, "_save_backup_index", side_effect=OSError("disk unavailable")
    ):
        with pytest.raises(BackupError):
            manager.create_backup()
    assert {path.name for path in manager.backup_dir.iterdir()} == before
    assert (manager.backup_dir / "backup_index.json").read_bytes() == old_index
    assert manager.verify_backup(previous.backup_id)
    assert len(manager.list_backups()) == 1

    # A failed exclusive creation must never delete an existing unindexed file.
    existing = manager.backup_dir / "backup_existing_full.db"
    existing.write_bytes(b"preserve existing file")
    with patch.object(
        manager, "_generate_backup_id", return_value="backup_existing_full"
    ):
        with pytest.raises(BackupError):
            manager.create_backup()
    assert existing.read_bytes() == b"preserve existing file"

    # Retention runs after the new snapshot commits; its failure does not turn
    # a persisted, usable backup into a failed creation result.
    manager.config.auto_cleanup = True
    with patch.object(
        manager, "cleanup_old_backups", side_effect=OSError("retention unavailable")
    ):
        persisted = manager.create_backup()
    assert manager.verify_backup(persisted.backup_id)


def test_failed_delete_index_save_keeps_artifact_and_record(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    info = manager.create_backup()
    with patch.object(
        manager, "_save_backup_index", side_effect=OSError("disk unavailable")
    ):
        with pytest.raises(OSError):
            manager.delete_backup(info.backup_id)
    assert Path(info.backup_path).exists()
    assert manager.get_backup(info.backup_id) is not None
    assert (
        BackupManager(database, manager.config).get_backup(info.backup_id) is not None
    )


def test_active_target_transaction_is_rejected(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    info = manager.create_backup()
    database.execute_query("BEGIN")
    database.execute_query("UPDATE items SET value='pending'")
    try:
        with pytest.raises(RecoveryError, match="active"):
            manager.restore_backup(info.backup_id)
        assert value(database) == "pending"
    finally:
        database.execute_query("ROLLBACK")


def test_restore_lock_timeout_preserves_target(database, tmp_path):
    manager = BackupManager(database, config(tmp_path, recovery_timeout=0.05))
    info = manager.create_backup()
    database.execute_query("UPDATE items SET value='keep'")
    other = sqlite3.connect(database.config.database_path, isolation_level=None)
    try:
        other.execute("BEGIN IMMEDIATE")
        other.execute("UPDATE items SET value='uncommitted writer'")
        start = time.monotonic()
        with pytest.raises(RecoveryError, match="timeout"):
            manager.restore_backup(info.backup_id)
        assert time.monotonic() - start < 2
        assert other.execute("SELECT value FROM items").fetchone() == (
            "uncommitted writer",
        )
    finally:
        other.rollback()
        other.close()
    assert value(database) == "keep"


def test_offline_restore_validates_and_avoids_artifact_destination(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    info = manager.create_backup()
    target = tmp_path / "restored.db"
    assert manager.restore_backup(info.backup_id, str(target))
    connection = sqlite3.connect(target)
    try:
        assert connection.execute("SELECT value FROM items").fetchone() == ("original",)
    finally:
        connection.close()
    with pytest.raises(RecoveryError):
        manager.restore_backup(info.backup_id, info.backup_path)
    with pytest.raises(RecoveryError):
        manager.restore_backup(info.backup_id, database.config.database_path)


def test_bounded_decompression_preserves_existing_destination(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"x" * 10000)
    compressed = tmp_path / "compressed"
    BackupCompressor.compress_file(source, compressed)
    target = tmp_path / "target"
    target.write_bytes(b"keep")
    with pytest.raises(BackupError, match="size limit"):
        BackupCompressor.decompress_file(compressed, target, max_bytes=100)
    assert target.read_bytes() == b"keep"


def test_bad_fernet_token_preserves_existing_destination(tmp_path):
    encrypted = tmp_path / "encrypted"
    encrypted.write_bytes(b"bad token")
    target = tmp_path / "target"
    target.write_bytes(b"keep")
    with pytest.raises(BackupError):
        BackupEncryptor().decrypt_file(encrypted, target)
    assert target.read_bytes() == b"keep"


def test_malformed_index_does_not_clear_existing_records(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    info = manager.create_backup()
    index = manager.backup_dir / "backup_index.json"
    index.write_text("invalid")
    with pytest.raises(BackupCorruptionError):
        manager._load_backup_index()
    assert manager.get_backup(info.backup_id) is not None
    assert index.read_text() == "invalid"


def test_external_artifact_reference_is_rejected_at_restart(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    manager.create_backup()
    index = manager.backup_dir / "backup_index.json"
    data = json.loads(index.read_text())
    data["backups"][0]["backup_path"] = database.config.database_path
    index.write_text(json.dumps(data))
    with pytest.raises(BackupCorruptionError):
        BackupManager(database, manager.config)
    assert value(database) == "original"


def test_nonfull_backup_types_cannot_claim_success(database, tmp_path):
    manager = BackupManager(database, config(tmp_path))
    for kind in (BackupType.INCREMENTAL, BackupType.DIFFERENTIAL, BackupType.SNAPSHOT):
        with pytest.raises(BackupError, match="Only full"):
            manager.create_backup(kind)
    assert manager.list_backups() == []


def test_automatic_backup_creates_snapshot_and_stops_promptly(database, tmp_path):
    manager = BackupManager(
        database, config(tmp_path, auto_backup=True, backup_interval=0.03)
    )
    with manager:
        deadline = time.monotonic() + 2
        while not manager.list_backups() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert manager.list_backups()
    assert not manager._backup_thread.is_alive()
    assert manager._last_backup_error is None


def test_abort_after_partial_online_copy_rolls_back_target(
    database, tmp_path, monkeypatch
):
    database.execute_query("CREATE TABLE payload (data BLOB)")
    database.execute_query("INSERT INTO payload VALUES (zeroblob(1048576))")
    manager = BackupManager(
        database, config(tmp_path, compression=False, recovery_timeout=0.1)
    )
    info = manager.create_backup()
    database.execute_query("UPDATE items SET value='keep'")
    database.execute_query("DROP TABLE payload")
    calls = []

    def clock():
        calls.append(1)
        return 0 if len(calls) == 1 else 1

    with monkeypatch.context() as changes:
        changes.setattr("dubchain.storage.backup.time.monotonic", clock)
        with pytest.raises(RecoveryError, match="timeout"):
            manager.restore_backup(info.backup_id)
    assert len(calls) >= 2
    assert value(database) == "keep"
    assert (
        database.execute_query(
            "SELECT name FROM sqlite_schema WHERE name='payload'"
        ).rows
        == []
    )
