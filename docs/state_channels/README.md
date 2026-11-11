# Local signed state channels

Version 0.3.0 implements a local balance ledger with real cryptographic update
validation. On-chain settlement, fraud-proof execution and older dispute/security
orchestration are not integrated with this API. Close, freeze and expire methods
set local lifecycle markers; they do not adjudicate or transfer real funds.

## Signed transfer

```python
import time
from dubchain.crypto.signatures import PrivateKey
from dubchain.state_channels import ChannelConfig, ChannelId, StateChannel, StateUpdate, StateUpdateType

keys = {name: PrivateKey.generate() for name in ("alice", "bob")}
channel = StateChannel(ChannelId.generate(), ChannelConfig(min_deposit=1))
assert channel.create_channel(
    list(keys), {"alice": 100, "bob": 100},
    {name: key.get_public_key() for name, key in keys.items()},
)
assert channel.open_channel()
update = StateUpdate(
    update_id="payment-1", channel_id=channel.channel_id, sequence_number=1,
    update_type=StateUpdateType.TRANSFER, participants=list(keys),
    state_data={"sender": "alice", "recipient": "bob", "amount": 10},
    timestamp=int(time.time()),
)
for name, key in keys.items():
    update.add_signature(name, key.sign(update.get_hash()))
assert channel.update_state(update)
assert channel.get_latest_state().balances == {"alice": 90, "bob": 110}
```

Updates bind the channel, participant list, sequence, timestamp, update type and
contents through a domain-separated canonical JSON hash. Validation checks pinned
keys, the configured quorum, every debiting participant's consent, integer amounts,
sequence advancement and total deposit conservation. Failed updates leave the
ledger unchanged. Conditional transfers execute only after their target time.

`get_latest_state()` returns an independent snapshot. `OffChainStateManager`
uses trusted caller-provided public keys and exposes mutable local state objects;
do not share it across a trust boundary. Imports accept only pending genesis
states whose balances equal their deposits and satisfy local limits. Remote
conflict candidates are not automatically adopted as authenticated state.

The earlier payment-record types remain available as `Legacy*` classes in
`channel_protocol` and `off_chain_state`. Their manager/compression/versioning APIs
are separate from this signed-update API. Older design examples for a unified
production settlement service have been removed because they did not describe
working integration.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/unit/test_state_channels*.py tests/unit/test_network_channel_regressions.py --timeout=30
```

See [network/channel contracts](../modules/network_channels.md),
[regressions](../../tests/unit/test_network_channel_regressions.py) and
[testing scope](../testing/README.md).

## Local orchestration

`ChannelManager` now serializes creation, opening, signed updates and local closure.
It validates pinned keys before updates, keeps independent state snapshots, retains
closed-channel information and isolates event handler failures. `STATE_UPDATED`
is an alias of `UPDATED`. `ChannelConfig.max_state_updates` caps accepted sequences.
Rejected operations produce bounded local audit records; they are not fraud proofs.

`StateUpdate.nonce` defaults to zero and is included in its signature hash and
serialized update. Adding the nonce changes channel update hashes; re-sign local
proposals using this version. This does not change core transaction hashing.
Conditional updates execute only after their signed target time.

The manager refuses unsigned imports and dispute/settlement operations. No deployed
contract address or resolved dispute is fabricated. A verified settlement backend
remains required before exposing a channel settlement service.

Dispute state evidence now requires a trusted prior state and pinned keys installed
through `EvidenceValidator.register_channel_context`. Wire evidence carries the full
signed update; its channel, sequence, hash and participants are checked together.
Submitting malformed or cross-channel evidence leaves dispute records unchanged.
Legacy field-shape checks and fabricated contract write acknowledgements were removed.
Equal timestamps and different sequence numbers do not establish equivocation.
