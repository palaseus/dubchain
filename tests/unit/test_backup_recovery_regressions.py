"""Real-file backup recovery and durable metadata regressions."""

import gzip
import json
from pathlib import Path
import sqlite3
import pytest
from dubchain.storage.backup import (
    BackupConfig,
    BackupManager,
    BackupError,
    BackupStatus,
    CompressionType,
)


def manager(tmp_path, compression=CompressionType.GZIP):
    return BackupManager(
        BackupConfig(
            backup_dir=str(tmp_path / "backups"),
            compression=compression,
            auto_cleanup=False,
        )
    )


def test_restart_preserves_enums_and_restores(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"original data")
    first = manager(tmp_path)
    backup_id = first.create_backup(str(source))
    assert backup_id
    restarted = manager(tmp_path)
    assert restarted.get_backup_info(backup_id).status == BackupStatus.VERIFIED
    assert restarted.restore_backup(backup_id, str(tmp_path / "restored"))
    assert (tmp_path / "restored").read_bytes() == b"original data"


def test_failed_gzip_restore_preserves_existing_destination(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"original")
    instance = manager(tmp_path)
    backup_id = instance.create_backup(str(source))
    info = instance.get_backup_info(backup_id)
    Path(info.backup_path).write_bytes(b"bad gzip payload")
    info.checksum = instance._calculate_checksum(Path(info.backup_path))
    target = tmp_path / "target"
    target.write_bytes(b"keep me")
    assert not instance.restore_backup(backup_id, str(target))
    assert target.read_bytes() == b"keep me"


def test_sqlite_wal_commits_are_in_snapshot(tmp_path):
    source = tmp_path / "live.db"
    database = sqlite3.connect(source)
    try:
        database.execute("PRAGMA journal_mode=WAL")
        database.execute("CREATE TABLE values_table (value TEXT)")
        database.execute("INSERT INTO values_table VALUES ('committed in WAL')")
        database.commit()
        instance = manager(tmp_path)
        backup_id = instance.create_backup(str(source))
        assert backup_id
        target = tmp_path / "restored.db"
        assert instance.restore_backup(backup_id, str(target))
        restored = sqlite3.connect(target)
        try:
            assert restored.execute("SELECT value FROM values_table").fetchall() == [
                ("committed in WAL",)
            ]
        finally:
            restored.close()
    finally:
        database.close()


def test_corrupt_metadata_is_preserved_and_reported(tmp_path):
    instance = manager(tmp_path)
    metadata = instance.backup_dir / "backup_metadata.json"
    metadata.write_text("invalid JSON")
    with pytest.raises(BackupError):
        manager(tmp_path)
    assert metadata.read_text() == "invalid JSON"


def test_metadata_cannot_reference_external_files(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"data")
    instance = manager(tmp_path)
    instance.create_backup(str(source))
    metadata = instance.backup_dir / "backup_metadata.json"
    data = json.loads(metadata.read_text())
    data["backups"][0]["backup_path"] = str(source)
    metadata.write_text(json.dumps(data))
    with pytest.raises(BackupError, match="outside"):
        manager(tmp_path)
    assert source.read_bytes() == b"data"


def test_backup_name_cannot_escape_directory(tmp_path):
    source = tmp_path / "source"
    source.write_text("data")
    assert manager(tmp_path).create_backup(str(source), name="../escaped") is None
    assert not (tmp_path / "escaped").exists()


def test_backup_directory_inside_source_is_rejected(tmp_path):
    instance = manager(tmp_path)
    assert instance.create_backup(str(tmp_path)) is None


def test_directory_links_cannot_produce_unrecoverable_archive(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "link").symlink_to(tmp_path / "outside")
    assert manager(tmp_path, CompressionType.TAR_GZ).create_backup(str(source)) is None


def test_directory_checksum_detects_renames_and_empty_directories(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "first").write_bytes(b"data")
    instance = manager(tmp_path, CompressionType.NONE)
    backup_id = instance.create_backup(str(source))
    assert backup_id
    info = instance.get_backup_info(backup_id)
    directory = Path(info.backup_path)
    assert not instance.restore_backup(backup_id, str(directory / "nested"))
    assert instance._verify_backup(info)
    (directory / "first").rename(directory / "second")
    assert not instance._verify_backup(info)
    (directory / "second").rename(directory / "first")
    assert instance._verify_backup(info)
    (directory / "empty").mkdir()
    assert not instance._verify_backup(info)
