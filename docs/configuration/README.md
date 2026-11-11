# Configuration

Configuration is module-specific Python data. The repository does not provide a
unified `Config.load` service or the YAML mainnet/testnet configuration files
shown in older examples. Use explicit dataclasses and keyword arguments.

```python
from dubchain.core.consensus import ConsensusConfig
from dubchain.network import ConnectionConfig, GossipConfig, TopologyConfig
from dubchain.storage import DatabaseConfig
from dubchain.state_channels import ChannelConfig

consensus = ConsensusConfig(max_transactions_per_block=100)
connections = ConnectionConfig(max_connections=10, min_connections=2)
gossip = GossipConfig(fanout=3, max_messages=1000)
topology = TopologyConfig(max_peers=20, min_peers=2)
database = DatabaseConfig(database_path="dubchain.sqlite3")
channel = ChannelConfig(min_deposit=1000, require_all_signatures=True)
```

Consensus timing, size, gas and transaction-count limits govern local block
validation/mining. Connection and gossip size/queue/TTL bounds constrain local
resources. Encryption flags do not activate an encrypted transport. Database
caching is explicit (`cacheable=True`), bounded and invalidated across writes;
index policy and per-index settings use different config classes.

See [SQLite configuration](../modules/storage/README.md),
[cache configuration](../modules/cache.md),
[network/channel contracts](../modules/network_channels.md) and
[consensus source](../../src/dubchain/core/consensus.py). Keep credentials and
private configuration out of version control; `.gitignore` excludes local secret
and wallet artifacts.
