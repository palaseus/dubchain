# Module index

| Module | Current guide | Source |
| --- | --- | --- |
| Core, crypto, wallet | [Contracts and compatibility](core_wallet.md) | [Core](../../src/dubchain/core), [crypto](../../src/dubchain/crypto), [wallet](../../src/dubchain/wallet) |
| Consensus | [Research mechanisms](consensus/README.md) | [Consensus](../../src/dubchain/consensus) |
| Storage | [SQLite and recovery](storage/README.md) | [Storage](../../src/dubchain/storage) |
| Cache | [Cache contracts](cache.md) | [Cache](../../src/dubchain/cache) |
| Network | [Transport and lifecycle](network_channels.md) | [Network](../../src/dubchain/network) |
| Channels | [Local signed ledger](../state_channels/README.md) | [Channels](../../src/dubchain/state_channels) |
| Bridge | [Research integration](../features/bridge.md) | [Bridge](../../src/dubchain/bridge) |
| Sharding | [Research integration](../features/sharding.md) | [Sharding](../../src/dubchain/sharding) |
| VM | [Research integration](../features/vm.md) | [VM](../../src/dubchain/vm) |

[Testing](../testing/README.md) lists the verified gates. Older experimental
orchestration and optional modules must be checked against their source before
reuse. The base installation covers core, storage, wallet and in-memory caching;
optional libraries are installed through the extras in `pyproject.toml`.
