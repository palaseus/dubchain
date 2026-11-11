# Quick start

Install Python 3.11+ and follow the [installation guide](../installation/README.md).
All commands below run from the checkout root.

```bash
python examples/basic_blockchain_demo.py
```

The demo mines initial funds before spending, signs transfers with a private key,
and validates the resulting chain. It runs locally without a network or GPU.

## A minimal chain

```python
from dubchain import Blockchain, PrivateKey
from dubchain.core.consensus import ConsensusConfig

# Zero minimum interval is for this local demonstration only.
chain = Blockchain(ConsensusConfig(min_block_interval=0, max_difficulty=8))
chain.create_genesis_block(coinbase_recipient="genesis", coinbase_amount=1_000_000)
alice = PrivateKey.generate()
bob = PrivateKey.generate().get_public_key().to_address()
alice_address = alice.get_public_key().to_address()
assert chain.mine_block(alice_address) is not None
transfer = chain.create_transfer_transaction(
    sender_private_key=alice, recipient_address=bob, amount=1_000, fee=10,
)
assert transfer is not None
assert chain.add_transaction(transfer)
assert chain.mine_block(alice_address) is not None
assert chain.get_balance(bob) == 1_000
assert chain.validate_chain()
```

This is a UTXO-based proof-of-work core. Research consensus modules are separate
interfaces. The old `Wallet.generate`, parameterless `mine_block`, and
`SmartContract.compile` examples did not match this implementation and have been
removed. See the [API index](../api/README.md) for source-level entry points.

## Storage and caching

The [SQLite guide](../modules/storage/README.md) contains executable index and
transaction examples. The [cache guide](../modules/cache.md) explains TTL,
hierarchy invalidation and optional external adapters. Neither requires a
running Redis or Memcached server for the local APIs.

## Networking and channels

Use `Peer(PeerInfo(...))` and await socket operations; see
[networking usage](../features/networking.md). The topology object records local
connection information and does not itself dial sockets. The
[channel guide](../state_channels/README.md) demonstrates a signed local update;
closing it does not settle funds on a chain.

## Verify your environment

```bash
python scripts/check_core.py
python scripts/check_storage.py
python -m pytest tests/unit --timeout=30
```

The full unit gate needs the CPU optional extras documented in the
[testing guide](../testing/README.md). Integration and hardware suites are
separate from this quick start.
