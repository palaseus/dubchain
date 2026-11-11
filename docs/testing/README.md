# Testing and CI

Run commands from the repository root with Python 3.11+ (local verification used
Python 3.12). Install only the dependencies needed for a gate:

```bash
python -m pip install -e ".[dev]"
ruff check src
python -m pip check
python scripts/check_core.py --junitxml=core-results.xml
python scripts/check_storage.py --junitxml=storage-results.xml
python -m build
```

The configured Ruff gate checks syntax and undefined names; it is not a claim of
full style, type or security coverage. Core and storage scripts select focused
regression suites; inspect their source for exact selections.

## Full unit gate

```bash
python -m pip install -e ".[dev,api,bridge,ml,cache]"
python -m pytest tests/unit --timeout=30 --junitxml=unit-results.xml
```

The latest local run passed **4,111 tests, zero failures and zero errors**. It
includes eleven transport/channel regressions, with actual localhost TCP framing,
wrong-key/tamper/replay rejection, debiting-party consent, and genesis-import
constraints. The previous focused core, cache and storage runs passed 861, 336
and 374 tests respectively; these overlap the unit suite and are not additive.

Some tests bind localhost sockets. A restricted sandbox must allow local socket
creation; a sandbox denial is not evidence of an application networking failure.
External cache clients are tested with controlled adapters; live Redis/Memcached
servers and GPU hardware were not part of this verification.

```bash
python -m pytest tests/unit/test_cache*.py --timeout=30
python -m pytest tests/unit/test_network*.py tests/unit/test_state_channels*.py --timeout=30
```

Select by directory for the full unit gate. `-m unit` only selects explicitly
marked tests and is not equivalent to `tests/unit`.

## Broader diagnostics

```bash
python -m pytest --continue-on-collection-errors --timeout=30 --junitxml=full-results.xml
python -m pytest tests/unit --timeout=30 --cov=dubchain --cov-report=html
```

The suite outside `tests/unit` is not claimed to pass. Older API, ML, performance,
bridge and channel orchestration tests can expose incomplete interfaces or
workload timeouts. Coverage must be generated; no 100% coverage is claimed.
Hardware, property, fuzz, adversarial and integration tests require separate
validation. Optional libraries alone do not complete missing service integrations.

## CI

[Checks](../../.github/workflows/checks.yml) runs core/build checks on Python
3.11–3.14 and separate unit, cache, storage and broad diagnostic jobs. JUnit results
are uploaded even on failures. The
[performance workflow](../../.github/workflows/performance-regression.yml)
publishes a bounded core report; a baseline must be supplied explicitly to enforce
performance thresholds. CI targets other than Python 3.12 were not locally run.

New regression tests should exercise externally observable behavior: committed
SQLite visibility, real signature verification, rollback after partial work and
bounded transport handling. Keep mock-based interface checks alongside these
behavioral tests, and do not turn incomplete behavior into simulated success.

See [contributing](../contributing/README.md) and
[installation](../installation/README.md).
