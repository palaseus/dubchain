"""Verified full file snapshots and SQLite backend backup orchestration.

The file API preserves its ID-based calls; database backups add authenticated
codecs, a durable index and verified online/offline recovery. Delta backups and
filesystem snapshots are reserved types and are not implemented.
"""

import gzip
from contextlib import closing
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
import time
import threading
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Union
import hashlib
import uuid
import math

from ..errors import ClientError
from ..logging import get_logger

logger = get_logger(__name__)


class BackupError(Exception):
    """Base exception for backup operations."""

    pass


class BackupType(Enum):
    """Backup types."""

    FULL = "full"
    INCREMENTAL = "incremental"
    DIFFERENTIAL = "differential"
    SNAPSHOT = "snapshot"


class BackupStatus(Enum):
    """Backup status."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    VERIFIED = "verified"
    CORRUPTED = "corrupted"


class CompressionType(Enum):
    """Compression types."""

    NONE = "none"
    GZIP = "gzip"
    TAR_GZ = "tar.gz"
    ZIP = "zip"


@dataclass
class BackupConfig:
    """Backup configuration."""

    backup_dir: str = "backups"
    max_backups: int = 10
    compression: CompressionType | bool = True
    verify_backups: bool = True
    auto_cleanup: bool = True
    retention_days: int = 30
    schedule_enabled: bool = False
    schedule_interval: int = 86400  # 24 hours in seconds

    backup_directory: str | None = None
    verify_backup: bool | None = None
    encryption: bool = False
    encryption_key: str | None = field(default=None, repr=False)
    auto_backup: bool = False
    backup_interval: float = 3600
    max_restore_bytes: int = 1024 * 1024 * 1024
    encryption_max_bytes: int = 256 * 1024 * 1024
    recovery_timeout: float = 30.0

    def __post_init__(self):
        if self.backup_directory is not None:
            if (
                self.backup_dir != "backups"
                and self.backup_dir != self.backup_directory
            ):
                raise ValueError("Conflicting backup directories")
            self.backup_dir = self.backup_directory
        self.backup_directory = self.backup_dir
        if self.verify_backup is not None:
            self.verify_backups = self.verify_backup
        self.verify_backup = self.verify_backups
        for value in (
            self.max_backups,
            self.max_restore_bytes,
            self.encryption_max_bytes,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("Backup limits must be positive integers")
        for value in (
            self.backup_interval,
            self.recovery_timeout,
            self.schedule_interval,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Backup intervals must be finite and positive")
        if not math.isfinite(self.retention_days) or self.retention_days < 0:
            raise ValueError("Backup retention must be finite and non-negative")
        if not isinstance(self.compression, bool):
            CompressionType(self.compression)


def _compression(value):
    return (
        (CompressionType.GZIP if value else CompressionType.NONE)
        if isinstance(value, bool)
        else CompressionType(value)
    )


@dataclass
class BackupInfo:
    """Backup information."""

    backup_id: str = ""
    backup_type: BackupType = BackupType.FULL
    source_path: str = ""
    backup_path: str = ""
    size_bytes: int = 0
    created_at: float = 0.0
    status: BackupStatus = BackupStatus.PENDING
    compression: CompressionType = CompressionType.NONE
    checksum: Optional[str] = None
    parent_backup_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    compressed_size: int = 0
    compression_ratio: float = 0.0
    database_version: str | None = None
    recovery_time: float = 0.0
    is_recoverable: bool = True
    dependencies: list = field(default_factory=list)


@dataclass
class BackupSchedule:
    """Backup schedule."""

    schedule_id: str
    name: str
    backup_type: BackupType
    source_paths: List[str]
    enabled: bool
    interval_seconds: int
    last_run: Optional[float] = None
    next_run: Optional[float] = None


class FileBackupManager:
    """Main backup manager."""

    def __init__(self, config: BackupConfig):
        """Initialize backup manager."""
        if config.encryption:
            raise BackupError(
                "File backups do not support encryption; use the database backup API"
            )
        self.config = replace(config, compression=_compression(config.compression))
        self.backup_dir = Path(config.backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.backups: Dict[str, BackupInfo] = {}
        self.schedules: Dict[str, BackupSchedule] = {}
        self.scheduler_thread = None
        self.running = False

        # Load existing backups
        self._load_backup_metadata()

        logger.info("Initialized backup manager")

    def start(self) -> None:
        """Start backup manager."""
        self.running = True

        if self.config.schedule_enabled:
            self.scheduler_thread = threading.Thread(
                target=self._scheduler_loop, daemon=True
            )
            self.scheduler_thread.start()

        logger.info("Backup manager started")

    def stop(self) -> None:
        """Stop backup manager."""
        self.running = False

        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)

        logger.info("Backup manager stopped")

    def create_backup(
        self,
        source_path: str,
        backup_type: BackupType = BackupType.FULL,
        name: Optional[str] = None,
    ) -> Optional[str]:
        """Create a backup."""
        try:
            if backup_type != BackupType.FULL:
                raise BackupError("Only full file backups are implemented")
            if name is not None and (
                not name
                or Path(name).name != name
                or name in (".", "..")
                or "\\" in name
            ):
                raise BackupError("Backup name must be a simple filename")
            source = Path(source_path).resolve()
            if source.is_dir() and self.backup_dir.resolve().is_relative_to(source):
                raise BackupError("Backup directory cannot be inside its source")
            backup_id = self._generate_backup_id()
            backup_name = name or f"backup_{backup_id}"

            # Determine backup path
            backup_path = self.backup_dir / f"{backup_name}_{backup_id}"

            # Create backup info
            backup_info = BackupInfo(
                backup_id=backup_id,
                backup_type=backup_type,
                source_path=source_path,
                backup_path=str(backup_path),
                size_bytes=0,
                created_at=time.time(),
                status=BackupStatus.PENDING,
                compression=self.config.compression,
            )

            # Update status to running
            backup_info.status = BackupStatus.RUNNING
            self.backups[backup_id] = backup_info

            logger.info(f"Starting backup {backup_id}: {source_path}")

            # Perform backup
            success = self._perform_backup(backup_info)

            if success:
                backup_info.status = BackupStatus.COMPLETED

                # Verify backup if enabled
                if self.config.verify_backups:
                    if self._verify_backup(backup_info):
                        backup_info.status = BackupStatus.VERIFIED
                    else:
                        backup_info.status = BackupStatus.CORRUPTED
                        logger.error(f"Backup verification failed: {backup_id}")
                        self._save_backup_metadata(backup_info)
                        return None

                # Save metadata
                self._save_backup_metadata(backup_info)

                # Cleanup old backups
                if self.config.auto_cleanup:
                    self._cleanup_old_backups()

                logger.info(f"Backup completed successfully: {backup_id}")
                return backup_id
            else:
                backup_info.status = BackupStatus.FAILED
                logger.error(f"Backup failed: {backup_id}")
                return None

        except Exception as e:
            logger.error(f"Error creating backup: {e}")
            return None

    def restore_backup(self, backup_id: str, target_path: str) -> bool:
        """Restore a backup."""
        try:
            if backup_id not in self.backups:
                logger.error(f"Backup {backup_id} not found")
                return False

            backup_info = self.backups[backup_id]

            if backup_info.status not in [
                BackupStatus.COMPLETED,
                BackupStatus.VERIFIED,
            ]:
                logger.error(
                    f"Cannot restore backup {backup_id}: status is {backup_info.status}"
                )
                return False

            if not self._verify_backup(backup_info):
                backup_info.status = BackupStatus.CORRUPTED
                return False

            logger.info(f"Restoring backup {backup_id} to {target_path}")

            # Perform restore
            success = self._perform_restore(backup_info, target_path)

            if success:
                logger.info(f"Backup restored successfully: {backup_id}")
                return True
            else:
                logger.error(f"Backup restore failed: {backup_id}")
                return False

        except Exception as e:
            logger.error(f"Error restoring backup: {e}")
            return False

    def list_backups(self) -> List[BackupInfo]:
        """List all backups."""
        return list(self.backups.values())

    def get_backup_info(self, backup_id: str) -> Optional[BackupInfo]:
        """Get backup information."""
        return self.backups.get(backup_id)

    def delete_backup(self, backup_id: str) -> bool:
        """Delete a backup."""
        try:
            if backup_id not in self.backups:
                logger.error(f"Backup {backup_id} not found")
                return False

            backup_info = self.backups[backup_id]

            # Delete backup file
            backup_path = Path(backup_info.backup_path)
            if backup_path.exists():
                if backup_path.is_file():
                    backup_path.unlink()
                elif backup_path.is_dir():
                    shutil.rmtree(backup_path)

            # Remove from registry
            del self.backups[backup_id]

            # Save updated metadata
            self._save_all_backup_metadata()

            logger.info(f"Deleted backup: {backup_id}")
            return True

        except Exception as e:
            logger.error(f"Error deleting backup: {e}")
            return False

    def verify_backup(self, backup_id: str) -> bool:
        """Verify a backup."""
        try:
            if backup_id not in self.backups:
                logger.error(f"Backup {backup_id} not found")
                return False

            backup_info = self.backups[backup_id]

            logger.info(f"Verifying backup: {backup_id}")

            success = self._verify_backup(backup_info)

            if success:
                backup_info.status = BackupStatus.VERIFIED
                logger.info(f"Backup verification successful: {backup_id}")
            else:
                backup_info.status = BackupStatus.CORRUPTED
                logger.error(f"Backup verification failed: {backup_id}")

            self._save_backup_metadata(backup_info)
            return success

        except Exception as e:
            logger.error(f"Error verifying backup: {e}")
            return False

    def create_schedule(self, schedule: BackupSchedule) -> bool:
        """Create a backup schedule."""
        try:
            self.schedules[schedule.schedule_id] = schedule
            self._save_schedule_metadata()

            logger.info(f"Created backup schedule: {schedule.schedule_id}")
            return True

        except Exception as e:
            logger.error(f"Error creating schedule: {e}")
            return False

    def _perform_backup(self, backup_info: BackupInfo) -> bool:
        """Perform the actual backup."""
        try:
            source_path = Path(backup_info.source_path)
            backup_path = Path(backup_info.backup_path)

            if not source_path.exists():
                logger.error(f"Source path does not exist: {source_path}")
                return False

            # Create backup based on type
            if backup_info.backup_type == BackupType.FULL:
                success = self._create_full_backup(
                    source_path, backup_path, backup_info
                )
            elif backup_info.backup_type == BackupType.INCREMENTAL:
                success = self._create_incremental_backup(
                    source_path, backup_path, backup_info
                )
            elif backup_info.backup_type == BackupType.DIFFERENTIAL:
                success = self._create_differential_backup(
                    source_path, backup_path, backup_info
                )
            elif backup_info.backup_type == BackupType.SNAPSHOT:
                success = self._create_snapshot_backup(
                    source_path, backup_path, backup_info
                )
            else:
                logger.error(f"Unknown backup type: {backup_info.backup_type}")
                return False

            if success:
                # Update backup info
                backup_path = Path(backup_info.backup_path)
                backup_info.size_bytes = self._get_path_size(backup_path)
                backup_info.checksum = self._calculate_checksum(backup_path)

            return success

        except Exception as e:
            logger.error(f"Error performing backup: {e}")
            return False

    def _create_full_backup(
        self, source_path: Path, backup_path: Path, backup_info: BackupInfo
    ) -> bool:
        """Capture SQLite through its online API; ordinary files use staged copies."""
        try:
            if source_path.is_file():
                with source_path.open("rb") as source:
                    is_sqlite = source.read(16) == b"SQLite format 3\x00"
                with tempfile.TemporaryDirectory(dir=self.backup_dir) as temporary:
                    snapshot = source_path
                    if is_sqlite:
                        snapshot = Path(temporary) / "snapshot.db"
                        with closing(
                            sqlite3.connect(
                                source_path.resolve().as_uri() + "?mode=ro", uri=True
                            )
                        ) as database:
                            destination = sqlite3.connect(snapshot)
                            try:
                                database.backup(destination)
                                if destination.execute(
                                    "PRAGMA quick_check"
                                ).fetchall() != [("ok",)]:
                                    raise BackupError(
                                        "SQLite snapshot integrity check failed"
                                    )
                            finally:
                                destination.close()
                    if self.config.compression == CompressionType.GZIP:
                        with (
                            snapshot.open("rb") as input_file,
                            gzip.open(f"{backup_path}.gz", "wb") as output,
                        ):
                            shutil.copyfileobj(input_file, output)
                        backup_info.backup_path = f"{backup_path}.gz"
                    else:
                        shutil.copy2(snapshot, backup_path)
                if is_sqlite:
                    backup_info.metadata["sqlite_snapshot"] = True
            else:
                if source_path.is_symlink() or any(
                    path.is_symlink() or not (path.is_file() or path.is_dir())
                    for path in source_path.rglob("*")
                ):
                    raise BackupError(
                        "Directory backups require regular files and directories"
                    )
                if self.config.compression == CompressionType.TAR_GZ:
                    with tarfile.open(f"{backup_path}.tar.gz", "w:gz") as archive:
                        archive.add(source_path, arcname=source_path.name)
                    backup_info.backup_path = f"{backup_path}.tar.gz"
                else:
                    shutil.copytree(source_path, backup_path)
            return True
        except Exception as error:
            logger.error(f"Error creating full backup: {error}")
            return False

    def _create_incremental_backup(
        self, source_path: Path, backup_path: Path, backup_info: BackupInfo
    ) -> bool:
        """Create incremental backup."""
        try:
            # Find the most recent full backup
            parent_backup = self._find_parent_backup(backup_info)

            if not parent_backup:
                logger.warning("No parent backup found, creating full backup instead")
                return self._create_full_backup(source_path, backup_path, backup_info)

            # Create incremental backup (simplified implementation)
            # In real implementation, would track file modifications
            return self._create_full_backup(source_path, backup_path, backup_info)

        except Exception as e:
            logger.error(f"Error creating incremental backup: {e}")
            return False

    def _create_differential_backup(
        self, source_path: Path, backup_path: Path, backup_info: BackupInfo
    ) -> bool:
        """Create differential backup."""
        try:
            # Find the most recent full backup
            parent_backup = self._find_parent_backup(backup_info)

            if not parent_backup:
                logger.warning("No parent backup found, creating full backup instead")
                return self._create_full_backup(source_path, backup_path, backup_info)

            # Create differential backup (simplified implementation)
            return self._create_full_backup(source_path, backup_path, backup_info)

        except Exception as e:
            logger.error(f"Error creating differential backup: {e}")
            return False

    def _create_snapshot_backup(
        self, source_path: Path, backup_path: Path, backup_info: BackupInfo
    ) -> bool:
        """Create snapshot backup."""
        try:
            # Snapshot backup (simplified implementation)
            # In real implementation, would use filesystem snapshots
            return self._create_full_backup(source_path, backup_path, backup_info)

        except Exception as e:
            logger.error(f"Error creating snapshot backup: {e}")
            return False

    def _perform_restore(self, backup_info: BackupInfo, target_path: str) -> bool:
        """Perform the actual restore."""
        try:
            backup_path = Path(backup_info.backup_path)
            target_path = Path(target_path)
            if backup_path.resolve() == target_path.resolve():
                raise BackupError("Restore destination cannot be the backup itself")
            if backup_path.is_dir() and target_path.resolve().is_relative_to(
                backup_path.resolve()
            ):
                raise BackupError("Restore destination cannot be inside the backup")

            if not backup_path.exists():
                logger.error(f"Backup file does not exist: {backup_path}")
                return False

            # Create target directory if it doesn't exist
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Stage file restores beside the destination so errors cannot
            # truncate an existing file. Database recovery requires an offline
            # destination: existing WAL/SHM state must never be mixed with it.
            if (
                backup_path.is_file()
                and backup_info.compression != CompressionType.TAR_GZ
            ):
                if target_path.is_symlink() or target_path.is_dir():
                    raise BackupError("File restore target must be a regular file")
                if backup_info.metadata.get("sqlite_snapshot") and any(
                    Path(str(target_path) + suffix).exists()
                    for suffix in ("-wal", "-shm")
                ):
                    raise BackupError("SQLite restore destination must be offline")
                descriptor, staged_name = tempfile.mkstemp(dir=target_path.parent)
                os.close(descriptor)
                staged = Path(staged_name)
                try:
                    opener = (
                        gzip.open
                        if backup_info.compression == CompressionType.GZIP
                        else open
                    )
                    with (
                        opener(backup_path, "rb") as source,
                        staged.open("wb") as output,
                    ):
                        shutil.copyfileobj(source, output)
                        output.flush()
                        os.fsync(output.fileno())
                    if backup_info.metadata.get("sqlite_snapshot"):
                        database = sqlite3.connect(
                            staged.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
                        )
                        try:
                            if database.execute("PRAGMA quick_check").fetchall() != [
                                ("ok",)
                            ]:
                                raise BackupError(
                                    "Restored SQLite integrity check failed"
                                )
                        finally:
                            database.close()
                    os.replace(staged, target_path)
                finally:
                    staged.unlink(missing_ok=True)
            elif backup_info.compression == CompressionType.TAR_GZ and str(
                backup_path
            ).endswith(".tar.gz"):
                # Stage a directory restore and reject links, special files and
                # paths outside the archived source before writing any members.
                if target_path.exists() or target_path.is_symlink():
                    raise BackupError("Directory restore target must not exist")
                root_name = Path(backup_info.source_path).name
                with tempfile.TemporaryDirectory(dir=target_path.parent) as staging:
                    with tarfile.open(backup_path, "r:gz") as tar:
                        members = tar.getmembers()
                        for member in members:
                            path = PurePosixPath(member.name)
                            if (
                                path.is_absolute()
                                or ".." in path.parts
                                or not path.parts
                                or path.parts[0] != root_name
                                or not (member.isfile() or member.isdir())
                            ):
                                raise BackupError("Unsafe archive member")
                        tar.extractall(staging, members=members, filter="data")
                    restored = Path(staging) / root_name
                    if not restored.is_dir():
                        raise BackupError(
                            "Archive does not contain the source directory"
                        )
                    restored.rename(target_path)
            else:
                if backup_path.is_file():
                    shutil.copy2(backup_path, target_path)
                else:
                    shutil.copytree(backup_path, target_path)

            return True

        except Exception as e:
            logger.error(f"Error performing restore: {e}")
            return False

    def _verify_backup(self, backup_info: BackupInfo) -> bool:
        """Verify backup integrity."""
        try:
            backup_path = Path(backup_info.backup_path)

            if not backup_path.exists():
                logger.error(f"Backup file does not exist: {backup_path}")
                return False

            # Verify checksum
            if backup_info.checksum:
                current_checksum = self._calculate_checksum(backup_path)
                if current_checksum != backup_info.checksum:
                    logger.error(
                        f"Checksum mismatch for backup {backup_info.backup_id}"
                    )
                    return False

            # Verify file structure
            if backup_info.compression == CompressionType.TAR_GZ:
                try:
                    with tarfile.open(backup_path, "r:gz") as tar:
                        tar.getmembers()  # This will raise an exception if corrupted
                except Exception as e:
                    logger.error(f"Tar file verification failed: {e}")
                    return False

            return True

        except Exception as e:
            logger.error(f"Error verifying backup: {e}")
            return False

    def _find_parent_backup(self, backup_info: BackupInfo) -> Optional[BackupInfo]:
        """Find parent backup for incremental/differential backups."""
        try:
            # Find the most recent full backup
            full_backups = [
                b
                for b in self.backups.values()
                if b.backup_type == BackupType.FULL
                and b.status in [BackupStatus.COMPLETED, BackupStatus.VERIFIED]
            ]

            if not full_backups:
                return None

            # Return the most recent full backup
            return max(full_backups, key=lambda b: b.created_at)

        except Exception as e:
            logger.error(f"Error finding parent backup: {e}")
            return None

    def _generate_backup_id(self) -> str:
        """Generate unique backup ID."""
        return f"backup_{uuid.uuid4().hex}"

    def _get_path_size(self, path: Path) -> int:
        """Get total size of path."""
        try:
            if path.is_file():
                return path.stat().st_size
            elif path.is_dir():
                total_size = 0
                for file_path in path.rglob("*"):
                    if file_path.is_file():
                        total_size += file_path.stat().st_size
                return total_size
            else:
                return 0
        except Exception:
            return 0

    def _calculate_checksum(self, path: Path) -> str:
        """Hash file bytes, or an unambiguous directory structure and contents."""
        hasher = hashlib.sha256()
        if path.is_file():
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(65536), b""):
                    hasher.update(chunk)
        elif path.is_dir():
            hasher.update(b"DUBCHAIN-DIRECTORY-2\0")
            for entry in sorted(path.rglob("*")):
                if entry.is_symlink() or not (entry.is_file() or entry.is_dir()):
                    raise BackupError("Unsupported directory backup member")
                name = entry.relative_to(path).as_posix().encode("utf-8")
                hasher.update(b"F" if entry.is_file() else b"D")
                hasher.update(len(name).to_bytes(8, "big"))
                hasher.update(name)
                if entry.is_file():
                    hasher.update(entry.stat().st_size.to_bytes(8, "big"))
                    with entry.open("rb") as source:
                        for chunk in iter(lambda: source.read(65536), b""):
                            hasher.update(chunk)
        else:
            raise BackupError("Backup path does not exist")
        return hasher.hexdigest()

    def _cleanup_old_backups(self) -> None:
        """Cleanup old backups based on retention policy."""
        try:
            cutoff_time = time.time() - (self.config.retention_days * 86400)

            # Find old backups
            old_backups = [
                backup_id
                for backup_id, backup_info in self.backups.items()
                if backup_info.created_at < cutoff_time
            ]

            # Delete old backups
            for backup_id in old_backups:
                self.delete_backup(backup_id)

            # Limit number of backups
            if len(self.backups) > self.config.max_backups:
                # Sort by creation time and delete oldest
                sorted_backups = sorted(
                    self.backups.items(), key=lambda x: x[1].created_at
                )

                excess_count = len(self.backups) - self.config.max_backups
                for backup_id, _ in sorted_backups[:excess_count]:
                    self.delete_backup(backup_id)

            logger.info(f"Cleaned up {len(old_backups)} old backups")

        except Exception as e:
            logger.error(f"Error cleaning up old backups: {e}")

    def _load_backup_metadata(self) -> None:
        metadata_file = self.backup_dir / "backup_metadata.json"
        if not metadata_file.exists():
            return
        try:
            data = json.loads(metadata_file.read_text())
            loaded = {}
            for item in data["backups"]:
                item = dict(item)
                item["backup_type"] = BackupType(item["backup_type"])
                item["status"] = BackupStatus(item["status"])
                item["compression"] = CompressionType(item["compression"])
                path = Path(item["backup_path"]).resolve()
                if (
                    not path.is_relative_to(self.backup_dir.resolve())
                    or path == self.backup_dir.resolve()
                ):
                    raise BackupError(
                        "Backup metadata references a path outside its directory"
                    )
                item["backup_path"] = str(path)
                info = BackupInfo(**item)
                if info.backup_id in loaded:
                    raise BackupError("Duplicate backup ID")
                loaded[info.backup_id] = info
            self.backups = loaded
        except Exception as error:
            raise BackupError(f"Cannot load backup metadata: {error}") from error

    def _save_backup_metadata(self, backup_info: BackupInfo) -> None:
        self._save_all_backup_metadata()

    def _save_all_backup_metadata(self) -> None:
        from dataclasses import asdict

        records = []
        for info in self.backups.values():
            data = asdict(info)
            for key in ("backup_type", "status", "compression"):
                data[key] = data[key].value
            data["backup_path"] = str(Path(info.backup_path).resolve())
            records.append(data)
        descriptor, temporary = tempfile.mkstemp(dir=self.backup_dir)
        try:
            with os.fdopen(descriptor, "w") as output:
                json.dump({"backups": records}, output, indent=2)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self.backup_dir / "backup_metadata.json")
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _save_schedule_metadata(self) -> None:
        """Save schedule metadata to disk."""
        try:
            metadata_file = self.backup_dir / "schedule_metadata.json"

            data = {
                "schedules": [
                    {
                        "schedule_id": schedule.schedule_id,
                        "name": schedule.name,
                        "backup_type": schedule.backup_type.value,
                        "source_paths": schedule.source_paths,
                        "enabled": schedule.enabled,
                        "interval_seconds": schedule.interval_seconds,
                        "last_run": schedule.last_run,
                        "next_run": schedule.next_run,
                    }
                    for schedule in self.schedules.values()
                ]
            }

            with open(metadata_file, "w") as f:
                json.dump(data, f, indent=2)

        except Exception as e:
            logger.error(f"Error saving schedule metadata: {e}")

    def _scheduler_loop(self) -> None:
        """Scheduler loop for automatic backups."""
        while self.running:
            try:
                current_time = time.time()

                for schedule in self.schedules.values():
                    if (
                        schedule.enabled
                        and schedule.next_run
                        and current_time >= schedule.next_run
                    ):
                        logger.info(f"Running scheduled backup: {schedule.schedule_id}")

                        # Run backup for each source path
                        for source_path in schedule.source_paths:
                            self.create_backup(source_path, schedule.backup_type)

                        # Update schedule
                        schedule.last_run = current_time
                        schedule.next_run = current_time + schedule.interval_seconds

                time.sleep(60)  # Check every minute

            except Exception as e:
                logger.error(f"Error in scheduler loop: {e}")


__all__ = [
    "BackupManager",
    "BackupInfo",
    "BackupConfig",
    "BackupSchedule",
    "BackupType",
    "BackupStatus",
    "CompressionType",
]


class BackupNotFoundError(BackupError):
    pass


class BackupCorruptionError(BackupError):
    pass


class RecoveryError(BackupError):
    pass


@dataclass
class RecoveryPlan:
    target_backup: BackupInfo
    recovery_type: str
    estimated_time: float | None
    steps: list
    rollback_plan: list
    data_loss_risk: str = "unknown"


from .backup_utils import BackupCompressor, BackupEncryptor, BackupValidator
from .database import SQLiteBackend
from copy import deepcopy
import re
import weakref


class BackupManager(FileBackupManager):
    """Compatible file API plus verified SQLite backend backup orchestration.

    File calls return backup IDs; backend calls return BackupInfo snapshots.
    """

    def __init__(self, backend, config=None):
        self._backend_mode = not isinstance(backend, BackupConfig)
        if not self._backend_mode:
            if config is not None:
                raise BackupError("Unexpected second configuration for file backups")
            super().__init__(backend)
            return
        if not isinstance(backend, SQLiteBackend):
            raise BackupError("Database backups require a SQLiteBackend")
        self.backend = backend
        self.config = config or BackupConfig()
        if _compression(self.config.compression) not in (
            CompressionType.NONE,
            CompressionType.GZIP,
        ):
            raise BackupError("Database backups support NONE or GZIP compression")
        if self.config.encryption and not self.config.encryption_key:
            raise BackupError(
                "Encrypted database backups require a retained encryption_key"
            )
        self._encryptor = (
            BackupEncryptor(
                self.config.encryption_key, self.config.encryption_max_bytes
            )
            if self.config.encryption_key
            else None
        )
        self.backup_dir = Path(self.config.backup_dir).resolve()
        self._backups = {}
        self.backups = self._backups
        self._lock = threading.RLock()
        self._running = False
        self._backup_thread = None
        self._stop_event = threading.Event()
        self._last_backup_error = None
        self._initialize()

    def _initialize(self):
        os.makedirs(self.backup_dir, mode=0o700, exist_ok=True)
        self._load_backup_index()

    def _generate_backup_id(self, backup_type=BackupType.FULL):
        if not self._backend_mode:
            return super()._generate_backup_id()
        return f"backup_{uuid.uuid4().hex}_{BackupType(backup_type).value}"

    def _path(self, path):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(self.backup_dir) or resolved == self.backup_dir:
            raise BackupError("Backup artifact must be inside the configured directory")
        return resolved

    def _create_backup_file(self, info, source_path=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", info.backup_id):
            raise BackupError("Invalid backup ID")
        destination = self.backup_dir / (info.backup_id + ".db")
        if source_path is not None and not Path(source_path).is_file():
            raise BackupError("Database file not found")
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(descriptor)
        try:
            if source_path is None:
                self.backend.backup(str(destination))
            else:
                source = Path(source_path)
                with source.open("rb") as stream:
                    database_file = stream.read(16) == b"SQLite format 3\x00"
                if database_file:
                    with closing(
                        sqlite3.connect(
                            source.resolve().as_uri() + "?mode=ro", uri=True
                        )
                    ) as database:
                        with closing(sqlite3.connect(destination)) as target:
                            database.backup(target)
                else:
                    shutil.copyfile(source, destination)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        return str(destination)

    def create_backup(self, *args, **kwargs):
        if not self._backend_mode:
            return super().create_backup(*args, **kwargs)
        return self._create_database_backup(*args, **kwargs)

    def _create_database_backup(self, backup_type=BackupType.FULL, source_path=None):
        backup_type = BackupType(backup_type)
        if backup_type != BackupType.FULL:
            raise BackupError("Only full database snapshots are implemented")
        with self._lock:
            info = BackupInfo(
                backup_id=self._generate_backup_id(backup_type),
                backup_type=backup_type,
                source_path=str(source_path or self.backend.config.database_path),
                created_at=time.time(),
                status=BackupStatus.RUNNING,
                compression=_compression(self.config.compression),
                is_recoverable=False,
                metadata={
                    "sqlite_snapshot": True,
                    "encrypted": bool(self.config.encryption),
                },
            )
            artifacts = []
            try:
                raw = Path(self._create_backup_file(info, source_path))
                artifacts.append(raw)
                if not BackupValidator.validate_database_backup(raw):
                    raise BackupCorruptionError(
                        "Snapshot is not a valid SQLite database"
                    )
                info.size_bytes = raw.stat().st_size
                final = raw
                if info.compression == CompressionType.GZIP:
                    compressed = raw.with_suffix(".db.gz")
                    artifacts.append(compressed)
                    BackupCompressor.compress_file(raw, compressed)
                    final = compressed
                if self.config.encryption:
                    encrypted = Path(str(final) + ".enc")
                    artifacts.append(encrypted)
                    self._encryptor.encrypt_file(final, encrypted)
                    final = encrypted
                info.backup_path = str(final)
                info.compressed_size = final.stat().st_size
                info.compression_ratio = (
                    info.compressed_size / info.size_bytes if info.size_bytes else 0.0
                )
                info.checksum = BackupValidator.calculate_checksum(final)
                info.status = BackupStatus.COMPLETED
                info.is_recoverable = True
                self._backups[info.backup_id] = info
                try:
                    self._save_backup_index()
                except Exception:
                    self._backups.pop(info.backup_id, None)
                    raise
                for path in artifacts:
                    if path != final:
                        path.unlink(missing_ok=True)
                # Cleanup follows a committed, verified new backup. Its failure
                # must not revoke a successfully persisted snapshot.
                if self.config.auto_cleanup:
                    try:
                        self.cleanup_old_backups()
                    except Exception as error:
                        logger.warning(
                            f"Backup persisted but retention failed: {error}"
                        )
                return deepcopy(info)
            except Exception as error:
                if info.backup_id not in self._backups:
                    for path in artifacts:
                        path.unlink(missing_ok=True)
                if isinstance(error, BackupError):
                    raise
                raise BackupError(f"Database backup failed: {error}") from error

    def _load_backup_index(self):
        with self._lock:
            path = self.backup_dir / "backup_index.json"
            if not path.exists():
                return
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("version", 1) != 1:
                    raise BackupError("Unsupported backup index version")
                staged = {}
                for item in data["backups"]:
                    info = BackupInfo(**item)
                    info.backup_type = BackupType(info.backup_type)
                    info.status = BackupStatus(info.status)
                    info.compression = CompressionType(info.compression)
                    if (
                        not isinstance(info.metadata, dict)
                        or type(info.metadata.get("encrypted", False)) is not bool
                    ):
                        raise BackupError("Invalid backup codec metadata")
                    if info.backup_type != BackupType.FULL or info.compression not in (
                        CompressionType.NONE,
                        CompressionType.GZIP,
                    ):
                        raise BackupError("Unsupported backup index format")
                    if (
                        not re.fullmatch(r"[A-Za-z0-9_-]+", info.backup_id)
                        or info.backup_id in staged
                    ):
                        raise BackupError("Invalid or duplicate backup ID")
                    if info.backup_path:
                        info.backup_path = str(self._path(info.backup_path))
                    else:
                        info.is_recoverable = False
                    staged[info.backup_id] = info
                self._backups.clear()
                self._backups.update(staged)
            except Exception as error:
                raise BackupCorruptionError(
                    f"Cannot load backup index: {error}"
                ) from error

    def _save_backup_index(self):
        from dataclasses import asdict
        from .backup_utils import staged_output

        with self._lock:
            records = []
            for info in self._backups.values():
                data = asdict(info)
                for key in ("backup_type", "status", "compression"):
                    data[key] = data[key].value
                if info.backup_path:
                    self._path(info.backup_path)
                records.append(data)
            with staged_output(self.backup_dir / "backup_index.json") as staged:
                staged.write_text(
                    json.dumps({"version": 1, "backups": records}, indent=2),
                    encoding="utf-8",
                )

    def list_backups(self):
        if not self._backend_mode:
            return super().list_backups()
        with self._lock:
            return [deepcopy(info) for info in self._backups.values()]

    def get_backup_info(self, identifier):
        if not self._backend_mode:
            return super().get_backup_info(identifier)
        with self._lock:
            return deepcopy(self._backups.get(identifier))

    get_backup = get_backup_info

    def verify_backup(self, identifier):
        if not self._backend_mode:
            return super().verify_backup(identifier)
        with self._lock:
            info = self._backups.get(identifier)
            return bool(
                info
                and info.checksum
                and info.backup_path
                and BackupValidator.validate_backup_file(
                    self._path(info.backup_path), info.checksum
                )
            )

    def _decode(self, info, directory):
        if self.config.encryption and not info.metadata.get("encrypted"):
            raise RecoveryError(
                "Encrypted recovery policy rejects a plaintext artifact"
            )
        path = self._path(info.backup_path)
        if not info.checksum or not BackupValidator.validate_backup_file(
            path, info.checksum
        ):
            raise BackupCorruptionError("Backup checksum verification failed")
        if info.metadata.get("encrypted"):
            if self._encryptor is None:
                raise RecoveryError("Recovery requires the original encryption key")
            decoded = Path(directory) / "decrypted"
            self._encryptor.decrypt_file(path, decoded)
            path = decoded
        if info.compression == CompressionType.GZIP:
            decoded = Path(directory) / "snapshot.db"
            BackupCompressor.decompress_file(
                path, decoded, self.config.max_restore_bytes
            )
            path = decoded
        if path.stat().st_size > self.config.max_restore_bytes:
            raise RecoveryError("Restored database exceeds configured size limit")
        if not BackupValidator.validate_database_backup(path):
            raise BackupCorruptionError(
                "Restored snapshot failed SQLite integrity checks"
            )
        return path

    def restore_backup(self, identifier, target_path=None):
        if not self._backend_mode:
            return super().restore_backup(identifier, target_path)
        with self._lock:
            info = self._backups.get(identifier)
            if info is None:
                raise BackupNotFoundError(f"Backup {identifier} not found")
            if not info.is_recoverable or info.status != BackupStatus.COMPLETED:
                raise RecoveryError(f"Backup {identifier} is not recoverable")
            with tempfile.TemporaryDirectory(dir=self.backup_dir) as directory:
                decoded = self._decode(info, directory)
                if target_path is not None:
                    target = Path(target_path).resolve()
                    if target == Path(self.backend.config.database_path).resolve():
                        raise RecoveryError(
                            "Use target_path=None to restore the connected backend"
                        )
                    if target == self.backup_dir or target.is_relative_to(
                        self.backup_dir
                    ):
                        raise RecoveryError(
                            "Restore destination cannot overwrite backup artifacts"
                        )
                    staged_info = replace(
                        info,
                        backup_path=str(decoded),
                        compression=CompressionType.NONE,
                        metadata={"sqlite_snapshot": True},
                    )
                    if not self._perform_restore(staged_info, str(target)):
                        raise RecoveryError("Offline database restoration failed")
                else:
                    with self.backend._lock:
                        destination = self.backend._require_connection()
                        if destination.in_transaction:
                            raise RecoveryError(
                                "Cannot restore an active caller transaction"
                            )
                        previous_busy_timeout = destination.execute(
                            "PRAGMA busy_timeout"
                        ).fetchone()[0]
                        destination.execute("PRAGMA busy_timeout=0")
                        deadline = time.monotonic() + self.config.recovery_timeout

                        def progress(status, remaining, total):
                            if (
                                status != sqlite3.SQLITE_DONE
                                and time.monotonic() >= deadline
                            ):
                                raise RecoveryError(
                                    "SQLite restore lock/progress timeout"
                                )

                        try:
                            with closing(
                                sqlite3.connect(
                                    decoded.resolve().as_uri() + "?mode=ro&immutable=1",
                                    uri=True,
                                )
                            ) as source:
                                source.backup(
                                    destination, pages=64, progress=progress, sleep=0.01
                                )
                        finally:
                            destination.execute(
                                f"PRAGMA busy_timeout={previous_busy_timeout}"
                            )
                            self.backend.clear_cache()
            return True

    def delete_backup(self, identifier):
        if not self._backend_mode:
            return super().delete_backup(identifier)
        with self._lock:
            if identifier not in self._backups:
                raise BackupNotFoundError(f"Backup {identifier} not found")
            info = self._backups[identifier]
            path = self._path(info.backup_path) if info.backup_path else None
            del self._backups[identifier]
            try:
                self._save_backup_index()
            except Exception:
                self._backups[identifier] = info
                raise
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError as error:
                    raise BackupError(
                        f"Index retired; artifact cleanup failed: {error}"
                    ) from error
            return True

    def cleanup_old_backups(self):
        if not self.config.auto_cleanup:
            return 0
        with self._lock:
            ordered = sorted(
                self._backups.values(), key=lambda info: info.created_at, reverse=True
            )
            cutoff = time.time() - self.config.retention_days * 86400
            selected = {
                info.backup_id
                for position, info in enumerate(ordered)
                if position >= self.config.max_backups or info.created_at < cutoff
            }
            for identifier in selected:
                self.delete_backup(identifier)
            return len(selected)

    def create_recovery_plan(self, identifier):
        info = self.get_backup(identifier)
        if info is None:
            raise BackupNotFoundError(f"Backup {identifier} not found")
        recoverable = info.is_recoverable and info.status == BackupStatus.COMPLETED
        return RecoveryPlan(
            info,
            "full_restore",
            None,
            [
                "Verify artifact checksum",
                "Decode and validate SQLite snapshot",
                "Reserve the target backend or close offline target connections",
                "Restore the verified snapshot",
            ],
            [
                "A failed online backup transaction is rolled back by SQLite",
                "Use a separately retained prior backup to reverse a successful recovery",
            ],
            "unknown" if recoverable else "high",
        )

    def start_auto_backup(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            reference, event, interval = (
                weakref.ref(self),
                self._stop_event,
                self.config.backup_interval,
            )

            def run():
                while not event.wait(interval):
                    manager = reference()
                    if manager is None:
                        break
                    try:
                        manager.create_backup()
                        manager._last_backup_error = None
                    except Exception as error:
                        manager._last_backup_error = str(error)
                        logger.error(f"Automatic database backup failed: {error}")
                    del manager

            self._backup_thread = threading.Thread(target=run, daemon=True)
            self._backup_thread.start()

    def stop_auto_backup(self):
        self._running = False
        self._stop_event.set()
        thread = self._backup_thread
        if thread and thread is not threading.current_thread():
            thread.join(timeout=2)

    def start(self):
        return self.start_auto_backup() if self._backend_mode else super().start()

    def stop(self):
        return self.stop_auto_backup() if self._backend_mode else super().stop()

    def __enter__(self):
        if self._backend_mode and self.config.auto_backup:
            self.start_auto_backup()
        elif not self._backend_mode:
            self.start()
        return self

    def __exit__(self, *_):
        self.stop()


__all__ += [
    "FileBackupManager",
    "BackupNotFoundError",
    "BackupCorruptionError",
    "RecoveryError",
    "RecoveryPlan",
    "BackupCompressor",
    "BackupEncryptor",
    "BackupValidator",
]
