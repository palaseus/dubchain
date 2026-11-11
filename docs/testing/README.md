# Testing and CI

Run commands from the repository root with Python 3.11+ (local verification used
Python 3.12). Install the dependencies needed by each gate:

```bash
python -m pip install -e ".[dev,api,bridge,ml,cache]"
ruff check src
python -m pip check
python scripts/check_core.py --junitxml=core-results.xml
python scripts/check_storage.py --junitxml=storage-results.xml
python scripts/check_managed_runtime.py --junitxml=managed-results.xml
python -m pytest --continue-on-collection-errors --timeout=30 --junitxml=full-results.xml
python -m build
python scripts/check_wheel.py
```

## Verified results

The latest full local run passed **4,610 tests, with zero failures or errors** in
389 seconds. This includes **all 4,206 unit tests**. The separate managed runtime
gate passed **92 checks**, which overlap the unit suite and are not additive.

There were **86 skips**: 75 existing disabled benchmark/property checks or module
collections, ten checks requiring unavailable accelerators, and one legacy hash
distribution check marked flaky. Optional neural models, live external chains,
GPU kernels and deployed bridge contracts are not validated by this result.
There were 21 warnings, including optional-library and numerical-fit warnings.
No coverage percentage is claimed.

The managed gate covers signed ledger replay, failed commits, competing writers,
AEAD and peer proofs, authentication/revocation, request limits, TLS admission
before handshakes, certificate rejection and bounded replication. It also runs
two actual node processes through signed publication, replication, publisher
outage readiness and durable restart, and verifies online backup restoration.

The package gate checks that the source archive includes deployment and test
files. It loads the built wheel in an isolated subprocess, verifies the node
entry point and imports, constructs the API, and restores a durable ledger from
an online backup. Package builds, dependency consistency and local documentation
links pass. The installed dependency audit reported no known vulnerabilities.

## Focused checks

```bash
python -m pytest tests/unit --timeout=30 --junitxml=unit-results.xml
python -m pytest tests/unit/test_cache*.py --timeout=30
python -m pytest tests/unit/test_network*.py tests/unit/test_state_channels*.py --timeout=30
python -m pytest tests/unit --timeout=30 --cov=dubchain --cov-report=html
```

Select by directory for the full unit gate. `-m unit` selects explicitly marked
tests and is not equivalent to `tests/unit`. The Ruff gate checks syntax and
undefined names; it is not full style, type or security analysis. Inspect the
focused scripts for their exact selections.

Some tests bind localhost sockets and start subprocesses. A restricted sandbox
must permit those operations. External cache clients use controlled adapters;
live Redis/Memcached servers and GPU hardware were not part of this verification.
Long-running ML and accelerator stress checks declare their workload deadlines.
Workflow smoke tests use explicit small search and sampling budgets.

## CI

[Checks](../../.github/workflows/checks.yml) runs core/build checks on Python
3.11–3.14 and separate unit, cache, storage, full-suite and managed runtime jobs.
The managed job also verifies package artifacts. JUnit results are uploaded even
on failure. Other Python versions are CI targets, not locally verified results.
The [performance workflow](../../.github/workflows/performance-regression.yml)
publishes a bounded core report; regression enforcement requires an explicit,
compatible baseline. No universal throughput or GPU speedup is claimed.

A passing suite does not complete experimental GraphQL/gRPC wiring, on-chain
channel settlement, permissionless fork choice or external bridge deployments.
The supported deployment boundary is documented in the
[managed node guide](../../deploy/README.md).

See [contributing](../contributing/README.md) and
[installation](../installation/README.md).
