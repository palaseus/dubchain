"""Manager boundaries must retain pinned keys and committed snapshots."""

import time

from dubchain.crypto.signatures import PrivateKey
from dubchain.state_channels.channel_manager import ChannelManager
from dubchain.state_channels.channel_protocol import (
    ChannelConfig,
    StateUpdate,
    StateUpdateType,
)


def test_manager_rejects_key_substitution_nonce_tampering_and_preserves_snapshots():
    manager = ChannelManager(ChannelConfig(min_deposit=1))
    keys = {name: PrivateKey.generate() for name in ("alice", "bob")}
    public = {name: key.get_public_key() for name, key in keys.items()}
    success, channel, errors = manager.create_channel(
        list(keys), dict.fromkeys(keys, 100), public
    )
    assert success and not errors
    assert manager.open_channel(channel)[0]
    update = StateUpdate(
        "one",
        channel,
        1,
        StateUpdateType.TRANSFER,
        list(keys),
        {"sender": "alice", "recipient": "bob", "amount": 10},
        int(time.time()),
        nonce=7,
    )
    for name, key in keys.items():
        update.add_signature(name, key.sign(update.get_hash()))
    changed = dict(public)
    changed["alice"] = PrivateKey.generate().get_public_key()
    assert not manager.update_channel_state(channel, update, changed)[0]
    update.nonce = 8
    assert not manager.update_channel_state(channel, update, public)[0]
    update.nonce = 7
    assert manager.update_channel_state(channel, update, public)[0]
    snapshot = manager.get_channel_info(channel)
    snapshot["balances"]["alice"] = 0
    assert manager.get_channel_info(channel)["balances"]["alice"] == 90
    assert manager.close_channel(channel)[0]
    assert manager.get_channel_info(channel)["status"] == "closed"
    assert not manager.update_channel_state(channel, update, public)[0]


def test_manager_does_not_claim_settlement_or_activate_unsigned_imports():
    manager = ChannelManager(ChannelConfig(min_deposit=1))
    keys = {name: PrivateKey.generate().get_public_key() for name in ("alice", "bob")}
    success, channel, _ = manager.create_channel(
        list(keys), dict.fromkeys(keys, 100), keys
    )
    assert success
    assert manager.open_channel(channel)[0]
    before = manager.get_channel_info(channel)
    success, dispute, errors = manager.initiate_dispute(channel, "alice", "withholding")
    assert not success and dispute is None and errors
    assert manager.get_channel_info(channel) == before
    assert not manager.import_channel_state(manager.export_channel_state(channel))
