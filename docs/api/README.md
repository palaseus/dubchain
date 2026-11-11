# API and source index

DubChain 0.3.0 exposes Python APIs. The separate REST, GraphQL and gRPC server code
still references missing services and mismatched interfaces; installing `[api]`
does not make those servers operational. There is no documented end-to-end HTTP
or Solidity deployment workflow in this release.

| Area | Entry points | Contract |
| --- | --- | --- |
| Chain | `dubchain.Blockchain`, `dubchain.PrivateKey` | [Quick start](../quickstart/README.md), [core source](../../src/dubchain/core/blockchain.py) |
| Transactions | `Transaction`, `TransactionInput`, `TransactionOutput` | [Transaction source](../../src/dubchain/core/transaction.py) |
| Wallet | `HDWallet`, `MnemonicGenerator`, BIP32 derivation | [Wallet compatibility](../modules/core_wallet.md), [wallet source](../../src/dubchain/wallet) |
| Cache | Memory/LRU/LFU/TTL, hierarchy, external adapters | [Cache contracts](../modules/cache.md) |
| SQLite | `SQLiteBackend`, `IndexManager`, migration/isolation/backup APIs | [Storage contracts](../modules/storage/README.md) |
| Peers | `Peer`, `PeerInfo`, `ConnectionManager`, `GossipProtocol` | [Network contracts](../modules/network_channels.md) |
| Topology | `NetworkTopology(TopologyConfig())`, `TopologyGraph` | [Topology source](../../src/dubchain/network/network_topology.py) |
| Channels | `StateChannel`, `StateUpdate`, `OffChainStateManager` | [Local signed channels](../state_channels/README.md) |

Use keyword arguments and inspect the source signature when working with legacy
modules. Record-based `Legacy*` types are distinct from the local signed channel
and peer-connection APIs; adapters have not been implemented for all older
orchestration modules. See the [module index](../modules/README.md) for research
integrations and the [testing guide](../testing/README.md) for verified scope.
