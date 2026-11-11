#!/usr/bin/env python3
"""Run verified SQLite, indexing, migration, recovery and isolation checks."""

import subprocess
import sys
from pathlib import Path

TESTS = [
    "tests/unit/test_storage_db.py",
    "tests/unit/test_storage_database.py",
    "tests/unit/test_storage_indexing.py",
    "tests/unit/test_storage_regressions.py",
    "tests/unit/test_storage_migrations.py",
    "tests/unit/test_migration_regressions.py",
    "tests/unit/test_backup_recovery_regressions.py",
    "tests/unit/test_storage_backup.py",
    "tests/unit/test_backend_backup_regressions.py",
    "tests/unit/test_storage_isolation.py",
    "tests/unit/test_isolation_regressions.py",
]

if __name__ == "__main__":
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "pytest", *TESTS, "--timeout=30", *sys.argv[1:]],
            cwd=Path(__file__).resolve().parents[1],
        )
    )
