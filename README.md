# DubChain

DubChain is a Python blockchain research and educational project. Version 0.3.0
includes a validated UTXO core, wallet primitives, bounded caches, SQLite storage,
peer transport and a local signed state-channel ledger. Bridge, legacy API, advanced
consensus, VM, governance, ML and accelerator modules are research integrations;
a passing unit suite does not establish production readiness or end-to-end support.

## Managed runtime

The new [managed node guide](deploy/README.md) covers the embedded durable ledger,
a private authenticated REST service and certificate-enrolled TLS replication.
Run `python -m dubchain.node --help` for commands. This deployment profile uses a
single publisher and verified followers. Broader experimental integrations remain
outside its supported deployment boundary.

## Installation

Python 3.11 or newer is required. From a checkout:

```bash
git clone https://github.com/palaseus/dubchain.git
cd dubchain
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -c "import dubchain; print(dubchain.__version__)"
```

On Windows, activate with `.venv\Scripts\activate`. Runtime and optional dependencies
are declared in [pyproject.toml](pyproject.toml).

| Extra | Purpose |
| --- | --- |
| `dev` | pytest, Hypothesis, Ruff and package build tools |
| `service` | Managed core REST service and node runtime |
| `api` | REST, GraphQL and gRPC libraries; server integration remains incomplete |
| `bridge` | HTTP/Web3 clients for chain-specific research |
| `cache` | Redis and Memcached clients; servers are configured separately |
| `ml` | CPU scientific and graph libraries |
| `ml-neural` | CPU ML plus PyTorch and graph neural models |
| `cuda` | PyTorch and CuPy for compatible CUDA 12.x environments |

```bash
python -m pip install -e ".[dev,api,bridge,ml,cache]"
```

Installing an extra supplies libraries, not a completed integration. GPU hardware,
live cache servers, bridge deployments and public API servers were not validated.
Cryptographic accelerator entry points use real CPU verification until GPU kernels
are independently validated.

## Quick start

Run the local demonstration, which creates genesis, mines funds, signs a transfer
and validates the resulting chain:

```bash
python examples/basic_blockchain_demo.py
```

For a shorter working example, see the [quick start](docs/quickstart/README.md).
The core uses `PrivateKey` and `Blockchain.create_transfer_transaction`; it does
not provide the former documentation's `Wallet.generate()` facade or Solidity
compiler/deployment workflow.

## Changes and compatibility in 0.3.0

- Core validation now enforces signatures, duplicate-spend rules, ordered UTXO
  updates, block ancestry, difficulty, fees, rewards, gas and mining limits.
- Transaction serialization now frames optional values and UTF-8 fields
  unambiguously. **Transaction signatures and hashes change.** Start a new
  research chain or explicitly migrate/replay old data; no automatic conversion
  is provided.
- Wallet mnemonics use complete BIP39 word lists and checksum validation. BIP32
  fingerprints and hardened child-number handling were corrected. Retain legacy
  keys and phrases; old nonstandard phrases cannot safely be regenerated as a
  migration strategy. See [core and wallet compatibility](docs/modules/core_wallet.md).
- Caches have bounded state and TTL handling, failure-aware hierarchy promotion,
  JSON external adapters, analytics and warming. See [cache contracts](docs/modules/cache.md).
- SQLite operations support atomic batches, real indexes, durable migrations,
  owned file-backed transactions and authenticated bounded backup recovery.
  See [storage contracts and migration requirements](docs/modules/storage/README.md).
- Peers use bounded length-prefixed TCP frames. Connection management owns socket
  lifecycle and maintenance tasks; gossip separates elapsed TTL from hop count.
  Routing sends through the destination socket. The managed runtime uses a
  separate mutually authenticated TLS transport with explicit certificate pins.
- Signed local channel updates bind channel identity, participants, sequence and
  transfer contents. Updates enforce quorum, debiting-party consent and balance
  conservation. On-chain settlement and dispute orchestration remain incomplete.
  See [network and channel API contracts](docs/modules/network_channels.md).

## Verification

From the repository root:

```bash
ruff check src
python -m pip check
python scripts/check_core.py
python scripts/check_storage.py
python -m pytest tests/unit --timeout=30
python -m build
```

The latest local Python 3.12 run passed **4,610 tests with zero failures or
errors**, including all **4,206 unit tests**. The managed runtime gate passed
**92 checks**. There were **86 skips** for existing disabled legacy tests,
unavailable accelerators and one legacy flaky check. Builds, package smoke
checks and the installed dependency audit passed. See the
[testing guide](docs/testing/README.md) for exact scope and CI details.

Legacy GraphQL/gRPC wiring, on-chain channel settlement, chain-specific bridges
and some ZKP backends retain incomplete interfaces or require external backends.
Passing tests do not turn those research integrations into deployed services.

```bash
python -m pytest --continue-on-collection-errors --timeout=30
```

## Performance

Generate a bounded report of valid core operations:

```bash
python scripts/benchmark_core.py --output performance-results.json
```

The performance workflow publishes reports. Regression enforcement requires an
explicit compatible baseline; no universal throughput or GPU speedup is claimed.
See [benchmarking](docs/performance/BENCHMARKING.md).

## Documentation and contributing

- [Documentation index](docs/README.md)
- [Installation](docs/installation/README.md)
- [API and source index](docs/api/README.md)
- [Architecture](docs/architecture/README.md)
- [Contributing](docs/contributing/README.md)
- [Issues](https://github.com/palaseus/dubchain/issues)

Changes should include relevant regression coverage and documentation. The CI
workflow separates core checks across Python 3.11–3.14, unit, cache, storage and
broader diagnostic runs. Local verification has used Python 3.12; other versions
are CI targets rather than locally verified results.

Released under the [MIT license](LICENSE).
