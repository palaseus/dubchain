"""Consistent online SQLite backup with private, atomic output publication."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile


def backup_database(source, destination):
    """Copy a live ledger snapshot without overwriting an existing backup.

    Logical block verification happens when the backup is opened as a ledger with
    its original genesis and consensus settings. This operation checks SQLite
    integrity and retains the WAL through SQLite's online backup API.
    """
    source, destination = Path(source), Path(destination).absolute()
    if source.is_symlink() or not source.is_file():
        raise ValueError("Source must be an existing regular ledger database")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".dubchain-backup-", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        with closing(
            sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
        ) as origin:
            tables = {
                row[0]
                for row in origin.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if not {"ledger_metadata", "ledger_blocks", "ledger_pending"} <= tables:
                raise ValueError("Source is not a managed ledger database")
            with closing(sqlite3.connect(temporary)) as target:
                origin.backup(target, pages=256)
                if target.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("Backup failed SQLite integrity validation")
                target.execute("PRAGMA journal_mode=DELETE")
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        # link is atomic and refuses an existing destination, including symlinks.
        os.link(temporary, destination)
        parent = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
        return destination
    finally:
        temporary.unlink(missing_ok=True)
