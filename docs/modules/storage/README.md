# SQLite storage and indexing

The base installation includes SQLite, indexing, atomic migrations and owned
transactions and database backup orchestration. See the [testing guide](../../testing/README.md) for verified scope.

```python
from dubchain.storage import DatabaseConfig, SQLiteBackend, IndexConfig, IndexManager

with SQLiteBackend(DatabaseConfig(database_path=":memory:")) as database:
    database.execute_query("CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT)")
    database.execute_query("INSERT INTO people VALUES (?, ?)", (1, "Alice"))
    indexes = IndexManager(database)
    index = indexes.create_index(IndexConfig("people_name", "people", ["name"]))
    assert index.search("Alice") == [{"id": 1, "name": "Alice"}]
    assert index.is_used_by_query("SELECT * FROM people WHERE name = ?", ("Alice",))
```

SQLite maintains persistent indexes as table rows change. Write rows through the
database backend; a persistent index refuses direct posting mutations. Index
creation, rebuild (`REINDEX`), analysis and removal execute actual SQL. Identifiers
must be simple names and are quoted; lookup values use bound parameters. Indexes
belong to the `main` database, so a temporary table cannot shadow their data source.
Partial-index predicates are trusted SQL expressions supplied by the application,
never user input. Unsupported spatial, bitmap and persistent full-text types fail
explicitly.
Creating, dropping, rebuilding or loading an index requires no active caller
transaction. These lifecycle calls reserve the backend connection while checking
and applying changes, preventing rollback from leaving a stale manager registry.

`IndexManager` tracks explicitly created or loaded indexes. Persistent indexes
survive closing the manager and database. Use `load_index(config)` to attach an
existing plain index after checking its columns, table and uniqueness. Loading
partial indexes is currently unsupported. `create_default_indexes()` adopts the
backend's existing default indexes without creating redundant copies.

Statistics report actual row and distinct-key counts from a single SQLite read
snapshot. `size_bytes` uses SQLite's `dbstat` virtual table where available and is
`None` otherwise. Usage counts cover explicit index-object lookups, not every SQL
query executed by SQLite. Maintenance analyzes indexes; it does not drop indexes
or rebuild them based on guessed fragmentation. Rebuilding is explicit.

`IndexManager()` without a backend manages local postings. `BTreeIndex` uses a
sorted list of keys and a dictionary of posting lists: range search is ordered,
but insertion has linear cost. `HashIndex` uses dictionary equality lookups.
SQLite implements either requested type with its native B-tree; a requested hash
type does not imply a native SQLite hash index. Local keys must be hashable, and
ordered keys must be mutually comparable. Rebuild preserves postings, and a
failed unique-key update preserves both existing entries. Local full-text search
is an explicit inverted index with AND semantics, not persistent SQL full-text
search.

## Transactions and query caching

Each backend uses one connection protected by a reentrant lock. An
`execute_transaction([(sql, params), ...])` batch holds that lock through commit
or rollback. Nested batches use savepoints. Successful batches and ordinary SQL
errors leave the caller's outer transaction open. SQLite operations such as
[`INSERT OR ROLLBACK`](https://www.sqlite.org/lang_conflict.html) can abort that
entire outer transaction. Explicit transaction-control statements inside a batch
are rejected. Manual transactions spanning multiple `execute_query` calls require
exclusive ownership by the caller; other threads must use atomic batches.

Query-result caching is disabled by default. Explicitly pass `cacheable=True`
only for deterministic `SELECT` statements without side effects. The caller is
responsible for determinism, including functions and virtual tables. Results are
private snapshots bounded by `query_cache_max_entries` and
`query_cache_max_bytes`. Transactions and other queries invalidate them;
SQLite data-version checks detect commits from other connections, including
attached databases. Mutating a returned row or result flag does not alter a cached
result. Active transactions bypass result caching.

The configured journal mode is respected. SQLite provides transaction semantics for both backend batches and the owned
transaction coordinator. `max_connections` does not
create a connection pool, and backup scheduling settings do not start a scheduler.
Direct `database.backup(path)` uses SQLite's online backup API and refuses the
source path or an active transaction. Backups and all other backend operations
share the connection lock.

## Compatibility and verification

`IndexConfig(name, table, columns, ...)` describes an individual index and stores
an immutable column tuple. Manager-wide settings moved to `IndexManagerConfig`.
`IndexDefinition` remains accepted by `create_index`, which now returns the
created index and raises `IndexError` on failure. Legacy enum strings `btree` and
`fulltext` remain readable; canonical values are `b_tree` and `full_text`.
Included columns and backend-specific options are unsupported. The retained
`rebuild_threshold` setting does not trigger automatic rebuilds.

Run the verified storage checks with:

```bash
python -m pip install -e ".[dev]"
python scripts/check_storage.py
```

The focused checks cover SQLite, indexing, migrations, file/database backups and
isolation. The full project still has networking and state-channel failures.

Implementation references: [SQLite CREATE INDEX](https://www.sqlite.org/lang_createindex.html),
[SQLite data_version](https://www.sqlite.org/pragma.html#pragma_data_version), and
[Python sqlite3](https://docs.python.org/3/library/sqlite3.html).

## Atomic migrations

`MigrationManager(database, directory)` now runs migrations on the connected
SQLite backend. Register a `Migration(version, name, description, up_sql,
down_sql)` or load literal definitions from the directory. SQL statements must
end in semicolons. The splitter preserves quoted semicolons and trigger bodies.
File loading parses literal metadata and SQL without executing Python files.
Generated files contain empty SQL that must be filled in before execution.

Each migration commits its schema/data changes and durable completion record in
one transaction. Ordinary failures roll changes back to a savepoint and persist
FAILED status. SQLite errors that abort the entire transaction can leave the
prior record unchanged; no completion record is written. A failed reverse
migration preserves the applied schema and its COMPLETED record. A multi-step
plan commits each migration separately; earlier successful steps remain applied
if a later step fails.

Planning uses numeric version order and explicit dependencies. Missing targets,
cycles, missing dependencies and numeric version aliases are rejected.
`rollback(target)` retains the target and reverses completed versions above it
in reverse dependency order; `rollback(None)` reverses all completed versions.
Rollback checks the complete plan for missing definitions and unsafe reverse
operations before starting. Completed dependents prevent direct rollback of
an ancestor. Keep definitions for all applied migrations.

Checksums prevent silently changing completed or rolled-back definitions.
Python callbacks are supported for programmatically registered migrations through
a query interface; they require an explicit `callback_revision`, which must be
changed whenever callback behavior changes. Callbacks are trusted application
code. SQL transaction-control, attachment, pragma and ledger-write operations are
rejected during execution. SQL progress checks enforce the timeout; blocking
Python callbacks must set their own I/O timeouts and are checked on return.

A fresh manager reloads durable records. Concurrent connections serialize migration
execution through `BEGIN IMMEDIATE` and recheck completion under that lock, so
reapplying an unchanged completed version is idempotent. The caller must provide
exclusive use of its backend during migration execution; active caller transactions
are rejected.

This replaces the old registry/runner helpers and file-copy backup helper with
`MigrationManager`, `MigrationExecutor`, and the backend's SQLite backup API.
`MigrationConfig` remains a constructor option for an owned SQLite backend;
its backup option creates an online SQLite backup before an apply plan. Explicit
rollback does not automatically restore a backup. Per-migration `timeout` controls
execution; legacy manager `timeout` and `max_retries` fields do not add retry
scheduling. Positional `Migration` arguments now place `up_sql` and `down_sql`
after the description; use `migration_type=` as a keyword if needed. A populated
legacy `schema_migrations` table requires explicit history conversion because its
records lack trustworthy content checksums; it is never silently adopted.

References: [SQLite savepoints](https://www.sqlite.org/lang_savepoint.html) and
[Python sqlite3 transaction control](https://docs.python.org/3/library/sqlite3.html#transaction-control).

## File-backup recovery

The existing `BackupManager(BackupConfig(backup_dir=...))` file API now captures
SQLite files with SQLite's online backup API before compression. This includes
committed WAL data. Restore validates the captured database and requires an
offline destination without WAL/SHM sidecars; the caller must close all database
connections before restoring. Ordinary file restores stage output beside the
destination and replace it after successful decoding, so failed decompression
preserves an existing destination. Directory restores require a new destination.
Directory sources must contain regular files and directories, without links.
File/directory backups are not an atomic snapshot of a changing directory tree.

Metadata writes use a staged file and atomic replacement. Restart reconstructs
enum values, rejects duplicate IDs and paths outside the backup directory, and
reports malformed metadata without overwriting it. Directory checksums now frame
entry type, relative path, file length and contents, including empty directories.
Old uncompressed directory backups used content-only checksums; recreate those
backups before relying on verification with this version. File and archive byte
checksums retain their existing format. Backup names cannot escape the configured
directory, and a backup directory inside the source tree is rejected.

The backend-oriented interface and authenticated codec helpers are documented
below. Incremental backups remain unsupported.

## Owned transactions and advisory locks

`TransactionIsolation(database)` now requires a connected, file-backed
`SQLiteBackend`. Each transaction owns a separate connection to that file;
`:memory:` databases are rejected because separate connections would see different
private databases. The base backend connection remains available for committed
reads. Caller transactions already active on that base connection are rejected
when beginning an owned transaction.

```python
from dubchain.storage import TransactionIsolation

with TransactionIsolation(database) as isolation:
    transaction = isolation.begin_transaction(timeout=10)
    isolation.write_with_isolation(
        transaction, "people", "UPDATE people SET name = ? WHERE id = ?", ("Bob", 1)
    )
    isolation.commit_transaction(transaction)
```

Commit publishes the owned connection's changes. Abort, failed SQL, expired
transaction access and context exit roll pending changes back, close the
connection and release its locks. Read calls enable SQLite's query-only mode;
transaction-control, attachment and pragma SQL cannot escape the coordinator.
Native SQLite conflicts fail promptly and abort that transaction; callers retry
from a new transaction after the writer releases it. There is no automatic replay.
SQL progress checks enforce query deadlines; native filesystem calls cannot be
forcibly interrupted. The optional context-manager monitor also aborts idle
expired transactions. Transaction and lock information methods return snapshots.

SQLite supplies the actual database isolation. WAL readers retain their snapshot
until their transaction ends, and a stale reader attempting to write can fail
with a snapshot conflict. `IsolationLevel` is shared with the database module.
The requested level is retained as metadata for compatibility; it does not switch
SQLite to statement-by-statement READ COMMITTED visibility or enable dirty reads.
See [SQLite isolation semantics](https://www.sqlite.org/isolation.html).

`LockManager` supplies process-local, nonblocking advisory locks with standard
shared/exclusive/intent compatibility, reentrant ownership, upgrades, FIFO waiting
and explicit cancellation. Resource names are caller supplied; the coordinator
does not parse SQL to infer table or row resources. Hierarchical parent/intent
locks are not acquired automatically. These locks coordinate callers using the
same manager; SQLite still enforces data consistency between connections and
processes. A resource-lock conflict queues the request and preserves the owned
transaction; callers retry that operation or abort explicitly. An expired queued
request is removed, while held locks remain owned until the transaction ends.

The monitor detects cycles in actual advisory wait queues and aborts the youngest
transaction, including rollback of its database writes. Stopping monitoring does
not end transactions; use `shutdown()` or context exit to abort all remaining
transactions. `IsolationConfig.max_concurrent_transactions` bounds owned
connections. Legacy `retry_count`/`max_retries` fields do not enable retries.
The simulated `MVCCManager`, `TransactionManager`, and standalone detector wrappers
were replaced by this coordinator. Legacy bare-level construction and the extra
SNAPSHOT enum member are no longer supported; SQLite WAL provides snapshots.

## Database backup orchestration

`BackupManager(database, config)` now provides a database-oriented interface in
addition to the file API. The forms intentionally have different return values:
file `create_backup(path)` returns an ID; database `create_backup()` returns a
`BackupInfo` snapshot. Database failures raise `BackupError` subclasses. Existing
file calls retain their ID/boolean behavior. `FileBackupManager(config)` explicitly
selects the legacy file API. Only full backups are implemented; incremental,
differential and filesystem-snapshot requests cannot report success.

```python
from dubchain.storage import BackupConfig, BackupManager

config = BackupConfig(backup_directory="database-backups", compression=True)
with BackupManager(database, config) as backups:
    info = backups.create_backup()
    assert backups.verify_backup(info.backup_id)
    # Restore this connected backend through SQLite's transactional backup API:
    backups.restore_backup(info.backup_id)
```

Database backup creation captures committed data through the online backup API,
validates the resulting standalone SQLite database and foreign keys, optionally
compresses/encrypts it, and commits its checksum and metadata to
`backup_index.json`. Interrupted index writes preserve the old index and clean up
new artifacts. Restart reconstructs records without scanning or executing backup
content. Invalid catalogs, duplicate IDs and artifact paths outside the configured
directory are rejected. Database records are separate from the file API's
`backup_metadata.json`; they are not automatically imported between interfaces.
Use one manager per database-backup directory: its reentrant lock coordinates
threads, but separate manager instances do not provide a shared catalog lock.
Information getters return independent snapshots.

`compression` accepts booleans or `CompressionType.NONE`/`GZIP` for database
backups. `backup_directory` aliases `backup_dir`, and `verify_backup` aliases
`verify_backups`. Database integrity checks and restore verification remain
mandatory even when the legacy verification option is false.

Encryption uses authenticated Fernet tokens. Set `encryption=True` and supply a
retained `encryption_key`; the manager never generates an unrecorded recovery key
or writes it into the catalog. New backend directories and raw snapshots are created with owner-only permissions
on POSIX. Existing backup directories must also be protected by the caller.
Construct a new manager when changing keys, and
retain keys needed for existing artifacts. A standalone `BackupEncryptor()` may
generate a key exposed through `.key`; its caller must retain that key. Fernet
processes each file in memory, bounded by `encryption_max_bytes` (256 MiB by
default). Decompression and restored database size are bounded by
`max_restore_bytes` (1 GiB by default). Failed authentication or decoding preserves
existing destinations. `encryption=True` also rejects plaintext artifacts during
recovery, preventing catalog flags from downgrading that recovery policy.

`restore_backup(id)` reserves the backend connection and replaces its contents
through SQLite's backup API. It rejects active caller transactions, clears result
caches and restores connection timeout settings on failure. A lock/progress timeout
aborts an unfinished copy; a regression verifies rollback after partial page
copying. `recovery_timeout` bounds progress/lock retries; native I/O calls are not
forcibly interruptible. The caller must have exclusive ownership of recovery and
coordinate other connections, transactions and in-memory application state.
Successful recovery changes committed data; no automatic safety copy of the
pre-recovery database is created. Retain a separate prior snapshot when reversal
of a successful recovery is required.

`restore_backup(id, target_path)` writes an offline destination through staged,
validated replacement. Close all target connections first; WAL/SHM sidecars,
backup-directory targets and the connected backend's path are rejected. Snapshot
validation uses read-only immutable SQLite connections to avoid creating WAL
sidecars. `BackupValidator.validate_database_backup` therefore applies to frozen,
self-contained snapshots, not live WAL databases.

`auto_backup=True` starts periodic full snapshots when entering the manager's
context. The worker uses `backup_interval`, records failures and stops waiting
promptly on context exit; an already-running snapshot may take longer than the
stop join timeout. Retention uses `max_backups` and `retention_days`. Deletion
retires the catalog entry before unlinking its artifact; failed catalog writes
preserve the artifact and record, while failed physical cleanup can leave an
unindexed file. Recovery plans list the actual steps and report unknown duration
and data-loss risk rather than inventing a forecast. Automatic replay, key
rotation, remote storage and delta backup chains are not implemented.

References: [SQLite backup API](https://www.sqlite.org/backup.html) and
[authenticated Fernet files](https://cryptography.io/en/latest/fernet/).
