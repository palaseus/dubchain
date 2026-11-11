"""Real transport and adversarial signed-state checks."""

import asyncio
from copy import deepcopy
import json
import time
from unittest.mock import AsyncMock, Mock

import pytest

from dubchain.crypto.signatures import PrivateKey
from dubchain.errors import NetworkError
from dubchain.network.connection_manager import ConnectionConfig, ConnectionManager
from dubchain.network.gossip import (
    GossipConfig,
    GossipMessage,
    GossipProtocol,
    MessageType,
)
from dubchain.network.message_router import MessageRouter
from dubchain.network.peer import Peer, PeerInfo
from dubchain.state_channels.channel_protocol import (
    ChannelConfig,
    ChannelId,
    InvalidStateUpdateError,
    StateChannel,
    StateUpdate,
    StateUpdateType,
)
from dubchain.state_channels.off_chain_state import OffChainStateManager


@pytest.mark.asyncio
async def test_tcp_fragmented_frame_and_metrics():
    finished = asyncio.Event()

    async def echo(reader, writer):
        try:
            size = int.from_bytes(await reader.readexactly(4), "big")
            payload = await reader.readexactly(size)
            frame = len(payload).to_bytes(4, "big") + payload
            for byte in frame:
                writer.write(bytes([byte]))
                await writer.drain()
                await asyncio.sleep(0)
        finally:
            writer.close()
            await writer.wait_closed()
            finished.set()

    server = await asyncio.start_server(echo, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    peer = Peer(PeerInfo("echo", "127.0.0.1", port, ""))
    async with server:
        try:
            assert await peer.connect()
            assert await peer.send_message(b"fragmented payload")
            assert (
                await asyncio.wait_for(peer.read_message(), 3) == b"fragmented payload"
            )
            assert peer.info.bytes_sent == peer.info.bytes_received == 18
            assert peer.info.messages_sent == peer.info.messages_received == 1
            await asyncio.wait_for(finished.wait(), 3)
        finally:
            await peer.disconnect()
    assert not peer.is_connected()


@pytest.mark.asyncio
async def test_tcp_oversize_header_disconnects_before_body_read():
    peer = Peer(PeerInfo("oversized", "localhost", 8000, ""))
    peer.reader = asyncio.StreamReader()
    peer.writer = Mock()
    peer.writer.wait_closed = AsyncMock()
    from dubchain.network.peer import PeerStatus

    peer._set_status(PeerStatus.CONNECTED)
    peer.reader.feed_data((peer.MAX_MESSAGE_SIZE + 1).to_bytes(4, "big"))
    with pytest.raises(NetworkError, match="size"):
        await asyncio.wait_for(peer.read_message(), 1)
    assert not peer.is_connected()


@pytest.mark.asyncio
async def test_router_delivers_to_destination_socket():
    router = MessageRouter()
    source, destination = Mock(spec=Peer), Mock(spec=Peer)
    source.get_peer_id.return_value = "source"
    destination.get_peer_id.return_value = "destination"
    destination.send_message.return_value = True
    router.add_peer(source)
    router.add_peer(destination)
    router.add_connection("source", "destination")
    assert await router.route_message("source", "destination", {"value": 7})
    source.send_message.assert_not_awaited()
    envelope = json.loads(destination.send_message.await_args.args[0])
    assert envelope["target"] == "destination"
    assert envelope["message"] == {"value": 7}


@pytest.mark.asyncio
async def test_connection_manager_cancels_owned_tasks():
    manager = ConnectionManager(ConnectionConfig(), "local")
    await manager.start()
    tasks = [manager.health_check_task, manager.keepalive_task]
    await manager.stop()
    assert all(task.done() for task in tasks)
    assert not manager.running
    assert not manager.pool.connections


@pytest.mark.asyncio
async def test_gossip_hop_forwarding_preserves_received_copy():
    protocol = GossipProtocol(GossipConfig(), "local")
    neighbor = Mock(spec=Peer)
    neighbor.get_peer_id.return_value = "neighbor"
    neighbor.is_connected.return_value = True
    neighbor.send_message.return_value = True
    protocol.add_peer(neighbor)
    message = GossipMessage("id", MessageType.BLOCK, "origin", {}, hop_count=2)
    await protocol._forward_message(message)
    assert message.hop_count == 2
    assert json.loads(neighbor.send_message.await_args.args[0])["hop_count"] == 3


@pytest.mark.asyncio
async def test_gossip_rejects_oversize_and_bounds_store():
    protocol = GossipProtocol(
        GossipConfig(max_messages=2, max_message_size=600), "local"
    )
    for i in range(5):
        await protocol.broadcast_message(MessageType.BLOCK, {"value": i})
    assert (
        len(protocol.messages)
        == len(protocol.duplicate_cache)
        == len(protocol.message_history)
        == 2
    )
    with pytest.raises(ValueError, match="size"):
        await protocol.broadcast_message(MessageType.BLOCK, {"value": "x" * 1000})
    assert len(protocol.messages) == 2


def opened_channel(require_all=True):
    keys = {name: PrivateKey.generate() for name in ("alice", "bob", "carol")}
    config = ChannelConfig(min_deposit=1, require_all_signatures=require_all)
    channel = StateChannel(ChannelId.generate(), config)
    assert channel.create_channel(
        list(keys),
        dict.fromkeys(keys, 100),
        {name: key.get_public_key() for name, key in keys.items()},
    )
    assert channel.open_channel()
    return channel, keys


def transfer(channel, keys, sender="alice", recipient="bob", quantity=10):
    update = StateUpdate(
        "update",
        channel.channel_id,
        1,
        StateUpdateType.TRANSFER,
        list(keys),
        {"sender": sender, "recipient": recipient, "amount": quantity},
        int(time.time()),
    )
    for name, key in keys.items():
        update.add_signature(name, key.sign(update.get_hash()))
    return update


def test_signed_update_tampering_is_atomic_and_replay_is_rejected():
    channel, keys = opened_channel()
    update = transfer(channel, keys)
    original = channel.get_latest_state().to_dict()
    corrupted = deepcopy(update)
    corrupted.state_data["amount"] = 50
    with pytest.raises(InvalidStateUpdateError):
        channel.update_state(corrupted)
    assert channel.get_latest_state().to_dict() == original
    assert channel.update_state(update)
    committed = channel.get_latest_state().to_dict()
    with pytest.raises(InvalidStateUpdateError):
        channel.update_state(update)
    assert channel.get_latest_state().to_dict() == committed


def test_majority_cannot_debit_unsigned_participant():
    channel, keys = opened_channel(require_all=False)
    update = transfer(channel, keys, sender="carol")
    del update.signatures["carol"]
    with pytest.raises(InvalidStateUpdateError, match="Debiting"):
        channel.update_state(update)
    assert channel.get_latest_state().balances["carol"] == 100


def test_channel_rejects_wrong_keys_and_cross_channel_signatures():
    channel, keys = opened_channel()
    update = transfer(channel, keys)
    update.signatures["alice"] = PrivateKey.generate().sign(update.get_hash())
    with pytest.raises(InvalidStateUpdateError):
        channel.update_state(update)
    update = transfer(channel, keys)
    update.channel_id = ChannelId.generate()
    with pytest.raises(InvalidStateUpdateError):
        channel.update_state(update)


def test_offchain_import_cannot_adopt_unsigned_advanced_state():
    channel, keys = opened_channel()
    channel.update_state(transfer(channel, keys))
    manager = OffChainStateManager(channel.config)
    assert not manager.import_state(channel.get_latest_state().to_dict())
    assert manager.get_channel_state(channel.channel_id) is None


def test_offchain_genesis_import_requires_original_deposits_and_local_limits():
    manager = OffChainStateManager(ChannelConfig(min_deposit=10))
    genesis = manager.create_channel_state(
        ChannelId.generate(), ["alice", "bob"], {"alice": 10, "bob": 10}
    ).to_dict()
    target = OffChainStateManager(manager.config)
    redistributed = deepcopy(genesis)
    redistributed["balances"] = {"alice": 0, "bob": 20}
    assert not target.import_state(redistributed)
    underfunded = deepcopy(genesis)
    underfunded["deposits"] = underfunded["balances"] = {"alice": 1, "bob": 1}
    underfunded["config"]["min_deposit"] = 0
    assert not target.import_state(underfunded)
    assert target.import_state(genesis)
