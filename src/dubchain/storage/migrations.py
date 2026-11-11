"""Atomic SQLite migrations with durable records and deterministic dependency plans."""

import ast
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time

from .database import DatabaseConfig, SQLiteBackend


class MigrationError(Exception):
    pass


class MigrationVersionError(MigrationError):
    pass


class MigrationConflictError(MigrationError):
    pass


class MigrationRollbackError(MigrationError):
    pass


class MigrationStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class MigrationType(Enum):
    SCHEMA = "schema"
    DATA = "data"
    INDEX = "index"
    CONSTRAINT = "constraint"
    FUNCTION = "function"
    TRIGGER = "trigger"


@dataclass
class Migration:
    version: str
    name: str
    description: str
    up_sql: str
    down_sql: str
    dependencies: list[str] = field(default_factory=list)
    rollback_safe: bool = True
    batch_size: int = 1000
    timeout: float = 300
    up_function: object = None
    down_function: object = None
    validate_up: object = None
    validate_down: object = None
    author: str = "DubChain Team"
    tags: list[str] = field(default_factory=list)
    migration_type: MigrationType = MigrationType.SCHEMA
    callback_revision: str = ""
    created_at: float = field(default_factory=time.time)
    status: MigrationStatus = MigrationStatus.PENDING
    executed_at: float | None = None
    error_message: str | None = None
    rollback_at: float | None = None


@dataclass
class MigrationRecord:
    version: str
    name: str
    status: MigrationStatus
    started_at: float
    completed_at: float | None = None
    execution_time: float = 0.0
    error_message: str | None = None
    batch_count: int = 0
    rows_affected: int = 0
    checksum: str = ""
    dependencies: list[str] = field(default_factory=list)


@dataclass
class MigrationPlan:
    migrations: list
    total_count: int
    estimated_time: float
    rollback_plan: list[str]
    dependencies_resolved: bool = True


@dataclass
class MigrationConfig:
    migrations_dir: str = "migrations"
    database_url: str = "sqlite:///dubchain.db"
    backup_dir: str = "backups"
    max_retries: int = 3
    timeout: int = 300
    enable_backup: bool = True
    enable_rollback: bool = True


def _version_key(version):
    if not MigrationValidator.validate_version(version):
        raise MigrationVersionError(f"Invalid migration version: {version!r}")
    if "_" in version:
        date, sequence = version.split("_")
        return (int(date), int(sequence), 0)
    parts = tuple(int(part) for part in version.split("."))
    return parts + (0,) * (3 - len(parts))


def _statements(sql):
    """Split complete SQLite statements, respecting triggers, comments and strings."""
    if not isinstance(sql, str):
        raise MigrationError("SQL must be a string")
    buffer, result = "", []
    for character in sql:
        buffer += character
        if character == ";" and sqlite3.complete_statement(buffer):
            result.append(buffer.strip().removesuffix(";"))
            buffer = ""
    # Trailing comments are allowed; incomplete statements are not.
    remainder = re.sub(r"--[^\n]*(?:\n|$)|/\*.*?\*/", "", buffer, flags=re.S).strip()
    if remainder or not result:
        raise MigrationError(
            "Migration SQL must contain complete semicolon-terminated statements"
        )
    return result


def _resolve(migrations, available=()):
    by_version = {migration.version: migration for migration in migrations}
    if len(by_version) != len(migrations):
        raise MigrationConflictError("Duplicate migration versions")
    keys = [_version_key(version) for version in by_version]
    if len(set(keys)) != len(keys):
        raise MigrationConflictError(
            "Migration versions have ambiguous numeric ordering"
        )
    visited, visiting, ordered = set(available), set(), []

    def visit(version):
        if version in visiting:
            raise MigrationConflictError("Cyclic migration dependencies")
        if version in visited:
            return
        if version not in by_version:
            raise MigrationConflictError(f"Missing migration dependency: {version}")
        visiting.add(version)
        migration = by_version[version]
        for dependency in migration.dependencies:
            visit(dependency)
        visiting.remove(version)
        visited.add(version)
        ordered.append(migration)

    for version in sorted(by_version, key=_version_key):
        visit(version)
    return ordered


class MigrationValidator:
    @staticmethod
    def validate_version(version):
        return (
            isinstance(version, str)
            and re.fullmatch(r"(?:[0-9]+(?:\.[0-9]+){0,2}|[0-9]{8}_[0-9]{3})", version)
            is not None
        )

    @staticmethod
    def validate_sql(sql):
        try:
            statements = _statements(sql)
            return not any(
                re.match(
                    r"\s*(?:DROP\s+(?:DATABASE|SCHEMA)|TRUNCATE)\b", statement, re.I
                )
                for statement in statements
            )
        except MigrationError:
            return False

    @staticmethod
    def validate_dependencies(migrations):
        try:
            _resolve(migrations)
            return True
        except MigrationError:
            return False


def _checksum(migration):
    callbacks = (
        migration.up_function,
        migration.down_function,
        migration.validate_up,
        migration.validate_down,
    )
    if (
        any(callback is not None for callback in callbacks)
        and not migration.callback_revision
    ):
        raise MigrationError(
            "Python migration callbacks require an explicit callback_revision"
        )
    payload = {
        key: getattr(migration, key)
        for key in (
            "version",
            "name",
            "up_sql",
            "down_sql",
            "dependencies",
            "rollback_safe",
            "callback_revision",
        )
    }
    payload["callbacks"] = [callback is not None for callback in callbacks]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


_TABLE = "dubchain_migration_records"
_TABLE_SQL = f"""CREATE TABLE IF NOT EXISTS main.{_TABLE} (
    version TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL,
    started_at REAL NOT NULL, completed_at REAL, execution_time REAL NOT NULL,
    error_message TEXT, batch_count INTEGER NOT NULL, rows_affected INTEGER NOT NULL,
    checksum TEXT NOT NULL, dependencies TEXT NOT NULL
)"""


def _read_records(connection):
    cursor = connection.execute(f"SELECT * FROM main.{_TABLE}")
    names = [column[0] for column in cursor.description]
    records = {}
    for values in cursor.fetchall():
        row = dict(zip(names, values))
        row["status"] = MigrationStatus(row["status"])
        row["dependencies"] = json.loads(row["dependencies"])
        records[row["version"]] = MigrationRecord(**row)
    cursor.close()
    return records


def _save_record(connection, record):
    data = asdict(record)
    data["status"] = record.status.value
    data["dependencies"] = json.dumps(record.dependencies)
    connection.execute(
        f"INSERT OR REPLACE INTO main.{_TABLE} ({','.join(data)}) VALUES ({','.join('?' for _ in data)})",
        tuple(data.values()),
    )


class _MigrationSession:
    """Callbacks receive a query-only interface to the current transaction."""

    def __init__(self, backend, deadline):
        self._backend, self._deadline = backend, deadline

    def execute_query(self, query, params=None):
        if time.monotonic() >= self._deadline:
            raise MigrationError("Migration timeout exceeded")
        return (
            self._backend.execute_query(query)
            if params is None
            else self._backend.execute_query(query, params)
        )

    def execute_transaction(self, queries):
        return [self.execute_query(query, params) for query, params in queries]


class MigrationExecutor:
    def __init__(self, backend):
        if not isinstance(backend, SQLiteBackend):
            raise MigrationError("Migration execution requires a SQLiteBackend")
        self.backend = backend
        self._lock = threading.RLock()
        with backend._lock:
            connection = backend._require_connection()
            if connection.in_transaction:
                raise MigrationError("Migration setup requires no active transaction")
            # Older records have no content checksum and cannot be trusted as the
            # new ledger. Require an explicit migration of that history.
            legacy = connection.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='schema_migrations'"
            ).fetchone()
            if (
                legacy
                and connection.execute(
                    "SELECT 1 FROM schema_migrations LIMIT 1"
                ).fetchone()
            ):
                raise MigrationConflictError(
                    "Legacy schema_migrations history requires explicit conversion"
                )
            backend.execute_query(_TABLE_SQL)

    def _run(self, migration, rollback=False):
        _version_key(migration.version)
        if not math.isfinite(migration.timeout) or migration.timeout <= 0:
            raise MigrationError("Migration timeout must be finite and positive")
        if rollback and not migration.rollback_safe:
            raise MigrationRollbackError("Migration is not marked rollback safe")
        function = migration.down_function if rollback else migration.up_function
        validate = migration.validate_down if rollback else migration.validate_up
        sql = migration.down_sql if rollback else migration.up_sql
        statements = [] if function else _statements(sql)
        checksum = _checksum(migration)
        start, wall = time.monotonic(), time.time()
        deadline = start + migration.timeout
        with self._lock, self.backend._lock:
            connection = self.backend._require_connection()
            if connection.in_transaction:
                raise MigrationError(
                    "Migration execution requires no active transaction"
                )
            old_timeout = connection.execute("PRAGMA busy_timeout").fetchone()[0]
            connection.execute(
                f"PRAGMA busy_timeout={max(1, min(old_timeout, int(migration.timeout * 1000)))}"
            )
            self.backend.clear_cache()
            try:
                connection.execute("BEGIN IMMEDIATE")
                records = _read_records(connection)
                previous = records.get(migration.version)
                if any(
                    version != migration.version
                    and _version_key(version) == _version_key(migration.version)
                    for version in records
                ):
                    raise MigrationConflictError(
                        "Migration version aliases an existing record"
                    )
                if (
                    previous
                    and previous.status != MigrationStatus.FAILED
                    and previous.checksum != checksum
                ):
                    raise MigrationConflictError(
                        "Recorded migration content has changed"
                    )
                if (
                    not rollback
                    and previous
                    and previous.status == MigrationStatus.COMPLETED
                ):
                    connection.commit()
                    migration.status = previous.status
                    return previous
                if rollback:
                    if not previous or previous.status != MigrationStatus.COMPLETED:
                        raise MigrationRollbackError(
                            "Only a completed migration can be rolled back"
                        )
                    if any(
                        record.status == MigrationStatus.COMPLETED
                        and migration.version in record.dependencies
                        for record in records.values()
                    ):
                        raise MigrationRollbackError(
                            "A completed migration still depends on this version"
                        )
                elif any(
                    dependency not in records
                    or records[dependency].status != MigrationStatus.COMPLETED
                    for dependency in migration.dependencies
                ):
                    raise MigrationConflictError(
                        "Migration dependencies are not completed"
                    )
                connection.execute("SAVEPOINT migration_work")
                record = MigrationRecord(
                    migration.version,
                    migration.name,
                    MigrationStatus.RUNNING,
                    wall,
                    checksum=checksum,
                    dependencies=list(migration.dependencies),
                )

                def authorize(action, arg1, arg2, database, origin):
                    if action in (
                        sqlite3.SQLITE_TRANSACTION,
                        sqlite3.SQLITE_SAVEPOINT,
                        sqlite3.SQLITE_ATTACH,
                        sqlite3.SQLITE_DETACH,
                        sqlite3.SQLITE_PRAGMA,
                    ):
                        return sqlite3.SQLITE_DENY
                    if action != sqlite3.SQLITE_READ and any(
                        isinstance(arg, str) and arg.casefold() == _TABLE
                        for arg in (arg1, arg2)
                    ):
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK

                connection.set_authorizer(authorize)
                connection.set_progress_handler(
                    lambda: int(time.monotonic() >= deadline), 1000
                )
                session = _MigrationSession(self.backend, deadline)
                before_changes = connection.total_changes
                try:
                    if function:
                        function(session)
                    else:
                        for statement in statements:
                            result = session.execute_query(statement)
                            record.batch_count += 1
                            record.rows_affected = connection.total_changes - before_changes
                    if validate and not validate(session):
                        raise MigrationError("Migration validation failed")
                    if time.monotonic() >= deadline:
                        raise MigrationError("Migration timeout exceeded")
                except BaseException as exc:
                    connection.set_authorizer(None)
                    connection.set_progress_handler(None, 0)
                    # OR ROLLBACK or an SQLite interrupt can abort the outer
                    # transaction itself. Never hide that original failure.
                    if connection.in_transaction:
                        connection.execute("ROLLBACK TO migration_work")
                        connection.execute("RELEASE migration_work")
                        if not rollback and isinstance(exc, Exception):
                            record.status = MigrationStatus.FAILED
                            record.error_message = str(exc)
                            record.completed_at = time.time()
                            record.execution_time = time.monotonic() - start
                            record.rows_affected = 0
                            _save_record(connection, record)
                        connection.commit()
                    raise
                finally:
                    connection.set_authorizer(None)
                    connection.set_progress_handler(None, 0)
                record.rows_affected = connection.total_changes - before_changes
                record.status = (
                    MigrationStatus.ROLLED_BACK
                    if rollback
                    else MigrationStatus.COMPLETED
                )
                record.completed_at = time.time()
                record.execution_time = time.monotonic() - start
                _save_record(connection, record)
                connection.execute("RELEASE migration_work")
                connection.commit()
                migration.status = record.status
                return record
            except BaseException as exc:
                if connection.in_transaction:
                    connection.rollback()
                if isinstance(exc, MigrationError) or not isinstance(exc, Exception):
                    raise
                error = MigrationRollbackError if rollback else MigrationError
                raise error(f"Migration {migration.version} failed: {exc}") from exc
            finally:
                connection.set_authorizer(None)
                connection.set_progress_handler(None, 0)
                connection.execute(f"PRAGMA busy_timeout={old_timeout}")
                self.backend.clear_cache()

    def execute_migration(self, migration):
        return self._run(migration)

    def rollback_migration(self, migration):
        return self._run(migration, rollback=True)

    def execute_up(self, migration):
        self.execute_migration(migration)
        return True

    def execute_down(self, migration):
        self.rollback_migration(migration)
        return True


class SQLiteMigrationExecutor(MigrationExecutor):
    def __init__(self, database_path):
        self._owned_backend = SQLiteBackend(DatabaseConfig(database_path=database_path))
        self._owned_backend.connect()
        super().__init__(self._owned_backend)

    def close(self):
        self._owned_backend.disconnect()


class MigrationLoader:
    """Load literal migration metadata without executing Python files."""

    def __init__(self, migrations_dir):
        self.migrations_dir = Path(migrations_dir)
        self.migrations_dir.mkdir(parents=True, exist_ok=True)

    def load_migrations(self):
        migrations = []
        for path in sorted(self.migrations_dir.glob("*.py")):
            try:
                values = {}
                for node in ast.parse(path.read_text(encoding="utf-8")).body:
                    if (
                        isinstance(node, ast.Expr)
                        and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)
                    ):
                        continue
                    if (
                        isinstance(node, ast.Assign)
                        and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)
                    ):
                        name = node.targets[0].id
                        if name not in {
                            "version",
                            "name",
                            "description",
                            "up_sql",
                            "down_sql",
                            "dependencies",
                            "rollback_safe",
                            "timeout",
                            "author",
                            "tags",
                        }:
                            raise MigrationError(
                                f"Unsupported migration metadata: {name}"
                            )
                        values[name] = ast.literal_eval(node.value)
                    elif isinstance(node, ast.FunctionDef) and node.name in (
                        "up",
                        "down",
                    ):
                        body = node.body[1:] if ast.get_docstring(node) else node.body
                        if len(body) != 1 or not isinstance(body[0], ast.Return):
                            raise MigrationError(
                                "File migration functions must return literal SQL"
                            )
                        values[node.name + "_sql"] = ast.literal_eval(body[0].value)
                    else:
                        raise MigrationError(
                            "Migration files must contain literal metadata and SQL"
                        )
                values.setdefault("description", "")
                values.setdefault("down_sql", "")
                migration = Migration(**values)
                _version_key(migration.version)
                migrations.append(migration)
            except Exception as exc:
                raise MigrationError(
                    f"Cannot load migration {path.name}: {exc}"
                ) from exc
        _resolve(migrations)
        return migrations


class MigrationManager:
    def __init__(self, backend, migrations_dir=None):
        self._owned_backend = isinstance(backend, MigrationConfig)
        self.config = backend if self._owned_backend else None
        if self._owned_backend:
            if not backend.database_url.startswith("sqlite:///"):
                raise MigrationError("Only SQLite migrations are supported")
            migrations_dir = backend.migrations_dir
            backend = SQLiteBackend(
                DatabaseConfig(database_path=backend.database_url[len("sqlite:///") :])
            )
            backend.connect()
        self.backend = backend
        self.migrations_dir = Path(migrations_dir or "migrations")
        self.loader = MigrationLoader(self.migrations_dir)
        self.executor = MigrationExecutor(backend)
        self._lock = threading.RLock()
        self._migrations = {}
        self._records = {}
        self._refresh_records()

    def _refresh_records(self):
        with self.backend._lock:
            self._records = _read_records(self.backend._require_connection())

    def register_migration(self, migration):
        _version_key(migration.version)
        with self._lock:
            if any(
                _version_key(version) == _version_key(migration.version)
                for version in self._migrations
            ):
                raise MigrationConflictError("Duplicate migration version")
            self._migrations[migration.version] = migration

    def load_migrations(self):
        with self._lock:
            migrations = self.loader.load_migrations()
            self._refresh_records()
            for migration in migrations:
                record = self._records.get(migration.version)
                if (
                    record
                    and record.status != MigrationStatus.FAILED
                    and record.checksum != _checksum(migration)
                ):
                    raise MigrationConflictError(
                        "Recorded migration content has changed"
                    )
            self._migrations = {
                migration.version: migration for migration in migrations
            }
            return migrations

    def create_migration(self, version, name, description=""):
        _version_key(version)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise MigrationError("Migration name must be a simple identifier")
        with self._lock:
            versions = (
                [migration.version for migration in self.loader.load_migrations()]
                + list(self._migrations)
                + list(self._records)
            )
            if any(
                _version_key(existing) == _version_key(version) for existing in versions
            ):
                raise MigrationConflictError("Migration version already exists")
            path = self.migrations_dir / f"{version}_{name}.py"
            values = dict(
                version=version,
                name=name,
                description=description,
                up_sql="",
                down_sql="",
            )
            with path.open("x", encoding="utf-8") as output:
                output.write(
                    '"""Fill in semicolon-terminated SQL before executing this migration."""\n'
                )
                for key, value in values.items():
                    output.write(f"{key} = {json.dumps(value)}\n")
            return path

    def _resolve_dependencies(self, migrations):
        completed = {
            version
            for version, record in self._records.items()
            if record.status == MigrationStatus.COMPLETED
        }
        return _resolve(migrations, completed)

    def get_pending_migrations(self):
        with self._lock:
            return [
                migration
                for migration in sorted(
                    self._migrations.values(),
                    key=lambda item: _version_key(item.version),
                )
                if migration.version not in self._records
                or self._records[migration.version].status != MigrationStatus.COMPLETED
            ]

    def create_migration_plan(self, target_version=None):
        with self._lock:
            if target_version is not None and target_version not in self._migrations:
                raise MigrationVersionError("Target migration does not exist")
            pending = self.get_pending_migrations()
            if target_version is not None:
                pending = [
                    migration
                    for migration in pending
                    if _version_key(migration.version) <= _version_key(target_version)
                ]
            ordered = self._resolve_dependencies(pending)
            # This is a configured timeout budget, not a measured runtime forecast.
            return MigrationPlan(
                ordered,
                len(ordered),
                sum(migration.timeout for migration in ordered),
                [migration.version for migration in reversed(ordered)],
            )

    def migrate(self, target_version=None):
        with self._lock:
            self._refresh_records()
            for version, record in self._records.items():
                migration = self._migrations.get(version)
                if (
                    migration
                    and record.status != MigrationStatus.FAILED
                    and record.checksum != _checksum(migration)
                ):
                    raise MigrationConflictError(
                        "Recorded migration content has changed"
                    )
            plan = self.create_migration_plan(target_version)
            if self.config and self.config.enable_backup and plan.migrations:
                directory = Path(self.config.backup_dir)
                directory.mkdir(parents=True, exist_ok=True)
                self.backend.backup(str(directory / f"migration-{time.time_ns()}.db"))
            try:
                for migration in plan.migrations:
                    self.executor.execute_migration(migration)
            finally:
                self._refresh_records()
            return True

    def rollback(self, target_version):
        """Keep target_version applied; undo all completed versions above it."""
        with self._lock:
            if self.config and not self.config.enable_rollback:
                raise MigrationRollbackError("Rollback is disabled")
            self._refresh_records()
            completed = {
                version: record
                for version, record in self._records.items()
                if record.status == MigrationStatus.COMPLETED
            }
            if target_version is not None and target_version not in completed:
                raise MigrationVersionError(
                    "Rollback target is not a completed migration"
                )
            selected = {
                version
                for version in completed
                if target_version is None
                or _version_key(version) > _version_key(target_version)
            }
            if any(version not in self._migrations for version in selected):
                raise MigrationRollbackError(
                    "Rollback requires all selected migration definitions"
                )
            if any(
                dependency in selected
                for version, record in completed.items()
                if version not in selected
                for dependency in record.dependencies
            ):
                raise MigrationRollbackError(
                    "Rollback would remove a retained migration's dependency"
                )
            ordered = _resolve(
                [self._migrations[version] for version in selected],
                set(completed) - selected,
            )
            # Preflight the entire rollback plan before making any changes.
            for migration in ordered:
                if not migration.rollback_safe or (
                    not migration.down_function
                    and not MigrationValidator.validate_sql(migration.down_sql)
                ):
                    raise MigrationRollbackError(
                        "Rollback plan contains an unsafe or missing reverse migration"
                    )
                if _checksum(migration) != completed[migration.version].checksum:
                    raise MigrationConflictError(
                        "Recorded migration content has changed"
                    )
            try:
                for migration in reversed(ordered):
                    self.executor.rollback_migration(migration)
            finally:
                self._refresh_records()
            return True

    def get_migration_status(self, version):
        with self._lock:
            record = self._records.get(version)
            return record.status if record else None

    def get_migration_history(self):
        with self._lock:
            return [
                replace(
                    self._records[version],
                    dependencies=list(self._records[version].dependencies),
                )
                for version in sorted(self._records, key=_version_key)
            ]

    def get_current_version(self):
        completed = [
            record.version
            for record in self.get_migration_history()
            if record.status == MigrationStatus.COMPLETED
        ]
        return max(completed, key=_version_key) if completed else None

    def initialize(self):
        self.load_migrations()
        return True

    def status(self):
        return {
            "pending": len(self.get_pending_migrations()),
            "completed": sum(
                record.status == MigrationStatus.COMPLETED
                for record in self._records.values()
            ),
            "failed": sum(
                record.status == MigrationStatus.FAILED
                for record in self._records.values()
            ),
            "total": len(self._migrations),
        }

    def cleanup(self):
        if self._owned_backend:
            self.backend.disconnect()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cleanup()
