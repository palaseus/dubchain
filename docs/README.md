# DubChain documentation

These guides describe the 0.3.0 implementation. Start with runnable examples and
module contracts; conceptual articles discuss research designs and may use
pseudocode. A module's presence does not establish a deployed or secure service.

## Setup and verification

- [Installation and optional dependencies](installation/README.md)
- [Quick start](quickstart/README.md)
- [Testing and CI](testing/README.md)
- [Contributing](contributing/README.md)
- [Configuration](configuration/README.md)

## Implementation contracts

- [Module index](modules/README.md)
- [Core validation, cryptography and wallet compatibility](modules/core_wallet.md)
- [Caches](modules/cache.md)
- [SQLite, indexing, migrations, isolation and backup](modules/storage/README.md)
- [Peer transport, connections, gossip and signed channel updates](modules/network_channels.md)
- [Networking usage](features/networking.md)
- [Local state channels](state_channels/README.md)
- [API and source index](api/README.md)

## Research and performance

- [Architecture overview](architecture/README.md)
- [Scientific architecture discussion](architecture/scientific-overview.md)
- [Consensus research](research/consensus-algorithms.md)
- [Consensus modules](modules/consensus/README.md)
- [Bridge research](features/bridge.md)
- [Sharding research](features/sharding.md)
- [VM research](features/vm.md)
- [Governance research](governance/README.md)
- [Performance measurement](performance/README.md)
- [Bounded benchmarking](performance/BENCHMARKING.md)

Known integration limits are described with their module contracts and in the
[root README](../README.md). Unit results do not certify API servers, on-chain
settlement, live bridge operation, distributed interoperability or GPU hardware.
