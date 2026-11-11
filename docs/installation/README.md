# Installation

## Requirements

Use Python 3.11 or newer and a virtual environment. Local verification uses Python
3.12; CI targets Python 3.11–3.14. GPU hardware and external servers are optional.

```bash
git clone https://github.com/palaseus/dubchain.git
cd dubchain
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -c "import dubchain; print(dubchain.__version__)"
python scripts/check_core.py
```

Windows activation: `.venv\Scripts\activate`. All remaining commands run from
the checkout root. Dependency declarations are in [pyproject.toml](../../pyproject.toml);
there is no `requirements.txt` installation path.

## Optional dependencies

| Extra | Libraries and intended use |
| --- | --- |
| `dev` | pytest/asyncio/cov/mock/timeout, Hypothesis, Ruff, build |
| `service` | Managed core REST service (FastAPI/Uvicorn) |
| `api` | FastAPI, Uvicorn, aiofiles, PyJWT, Strawberry GraphQL, gRPC |
| `bridge` | aiohttp, Web3 7 and base58 |
| `cache` | Redis and pymemcache clients |
| `ml` | SciPy, pandas, scikit-learn, NetworkX |
| `ml-neural` | CPU ML plus PyTorch and torch-geometric |
| `cuda` | PyTorch and cupy-cuda12x; requires a compatible environment |

```bash
python -m pip install -e ".[dev,api,bridge,ml,cache]"
python -m pytest tests/unit --timeout=30
```

The base installation includes cryptography, NumPy, psutil, websockets and the
BIP39 mnemonic package. `dev` does not install CUDA or neural ML. Extras supply
libraries but do not complete server, bridge or channel orchestration APIs; see
[API limits](../api/README.md). Redis/Memcached adapters require separately
configured servers for live use. The unit gate uses controlled clients.

## Build and validate

```bash
ruff check src
python -m pip check
python scripts/check_storage.py
python -m build
```

Builds produce a wheel and source distribution in `dist/`. Local environments,
build output, caches, keys, wallets and generated databases must remain ignored
by Git. See [testing](../testing/README.md) for the full gate and diagnostics.

## Updating an existing checkout

Preserve local work before synchronizing:

```bash
git pull --ff-only origin main
python -m pip install -e ".[dev,api,bridge,ml,cache]"
python -m pytest tests/unit --timeout=30
```

Before reusing old data, read [core/wallet compatibility](../modules/core_wallet.md)
and [storage migration requirements](../modules/storage/README.md). Version 0.3.0
changes transaction hashes and rejects nonstandard mnemonic checksums. There is
no automatic chain-data or legacy-wallet conversion.

Continue with the [quick start](../quickstart/README.md) or report installation
issues at [GitHub Issues](https://github.com/palaseus/dubchain/issues).
