# API and source index

The managed core REST factory now serves durable ledger reads and signed
transaction/block submission. See the [operating guide](../../deploy/README.md)
for authentication, limits and deployment. Legacy GraphQL/gRPC and experimental
wallet/contract/bridge server integrations remain incomplete.

| Area | Entry points | Contract |
| --- | --- | --- |
| Chain | `dubchain.Blockchain`, `dubchain.PrivateKey` | [Quick start](../quickstart/README.md), [core source](../../src/dubchain/core/blockchain.py) |
| Managed ledger | `DurableLedger`, `backup_database`, `dubchain-node` | [Operation and recovery](../../deploy/README.md), [ledger source](../../src/dubchain/core/ledger.py) |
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
