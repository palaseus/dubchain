# Contributing

Use the [installation guide](../installation/README.md) to create an environment.
The repository is a research project; changes should distinguish working behavior
from conceptual designs and experimental integrations.

## Before committing

```bash
python -m pip install -e ".[dev,api,bridge,ml,cache]"
ruff check src
python -m pip check
python scripts/check_core.py
python scripts/check_storage.py
python -m pytest tests/unit --timeout=30
python -m build
git diff --check
```

Run relevant focused tests while implementing; run the full unit gate before a
release or a broad change. See [testing and CI](../testing/README.md) for dependency
and socket requirements, diagnostics and scope. Ruff currently enforces syntax
and undefined-name checks, not a comprehensive style or typing policy.

## Implementation and documentation

- Exercise actual signature verification, persistence, rollback and transport
  boundaries in regressions; do not replace failures with simulated success.
- Preserve atomicity and bounded resource use. Validate values before mutation.
- Keep optional dependencies out of CPU-only import paths where possible.
- Update the relevant module guide for changed public APIs or data formats.
- Include migration requirements when serialization, hashes or storage formats change.
- Label pseudocode and planned integrations. Do not claim production readiness,
  security certification, coverage percentages or speedups without evidence.
- Check relative documentation links and run runnable examples after editing them.

## Pull requests

Describe the concrete problem, resulting behavior, compatibility impact and
validation. Separate locally verified checks from CI targets and unverified
hardware/live services. Do not commit private keys, wallet data, secrets,
databases, logs, virtual environments or generated build artifacts.

Use [GitHub Issues](https://github.com/palaseus/dubchain/issues) to report a bug with
a minimal reproducer, Python version and relevant traceback. Never include secrets.
See the [module index](../modules/README.md) for code and contract references.
