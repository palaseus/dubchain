"""Real mutually authenticated TLS connections and hostile frame handling."""

import asyncio
import ssl

import pytest

from dubchain.network.tls_transport import (
    SecureConnection,
    TLSMessageServer,
    TransportConfig,
    client_context,
    server_context,
)


def contexts(certificates, client="alice"):
    server_cert, server_key, fingerprint = certificates["bob"]
    client_cert, client_key, _ = certificates[client]
    return (
        server_context(certificates["ca"], server_cert, server_key),
        client_context(certificates["ca"], client_cert, client_key),
        fingerprint,
    )


@pytest.mark.asyncio
async def test_two_nodes_exchange_frames_over_pinned_mutual_tls(certificates):
    server_ssl, client_ssl, fingerprint = contexts(certificates)
    seen = []

    async def handler(peer, message):
        seen.append((peer, message))
        return b"reply:" + message

    config = TransportConfig("test-network")
    server = TLSMessageServer(server_ssl, config, {certificates["alice"][2]}, handler)
    host, port = await server.start()
    try:
        async with await SecureConnection.connect(
            host, port, client_ssl, config, fingerprint
        ) as client:
            assert client.peer_fingerprint == fingerprint
            await client.send(b"hello")
            assert await client.receive() == b"reply:hello"
            assert seen == [(certificates["alice"][2], b"hello")]
    finally:
        await server.stop()
    assert not server._tasks and not server.admission.connection_counts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attack", ["wrong_network", "wrong_server_pin", "unlisted_client", "wrong_hostname"]
)
async def test_tls_rejects_identity_network_and_hostname_mismatch(certificates, attack):
    server_ssl, client_ssl, fingerprint = contexts(
        certificates, "mallory" if attack == "unlisted_client" else "alice"
    )
    seen = []

    async def handler(peer, message):
        seen.append(message)

    server = TLSMessageServer(
        server_ssl, TransportConfig("main"), {certificates["alice"][2]}, handler
    )
    host, port = await server.start()
    config = TransportConfig("other" if attack == "wrong_network" else "main")
    if attack == "wrong_server_pin":
        fingerprint = "0" * 64
    try:
        with pytest.raises((ValueError, OSError, asyncio.IncompleteReadError)):
            await SecureConnection.connect(
                host,
                port,
                client_ssl,
                config,
                fingerprint,
                server_hostname="untrusted.example"
                if attack == "wrong_hostname"
                else None,
            )
        assert not seen
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_tls_rejects_oversize_header_without_waiting_for_body(certificates):
    server_ssl, client_ssl, fingerprint = contexts(certificates)
    seen = []

    async def handler(peer, message):
        seen.append(message)

    config = TransportConfig("test", max_frame_size=256, timeout=1)
    server = TLSMessageServer(server_ssl, config, {certificates["alice"][2]}, handler)
    host, port = await server.start()
    try:
        client = await SecureConnection.connect(
            host, port, client_ssl, config, fingerprint
        )
        client.writer.write((257).to_bytes(4, "big"))
        await client.writer.drain()
        with pytest.raises((OSError, asyncio.IncompleteReadError)):
            await client.receive()
        await client.close()
        assert not seen
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_tls_bounds_connections_and_closes_idle_peers(certificates):
    server_ssl, client_ssl, fingerprint = contexts(certificates)

    async def handler(peer, message):
        return message

    config = TransportConfig("test", max_connections=1, timeout=0.3)
    server = TLSMessageServer(server_ssl, config, {certificates["alice"][2]}, handler)
    host, port = await server.start()
    try:
        first = await SecureConnection.connect(
            host, port, client_ssl, config, fingerprint
        )
        with pytest.raises((OSError, asyncio.IncompleteReadError)):
            await SecureConnection.connect(host, port, client_ssl, config, fingerprint)
        await asyncio.sleep(0.4)
        with pytest.raises((OSError, asyncio.IncompleteReadError)):
            await first.receive()
        await first.close()
    finally:
        await server.stop()
    assert not server._tasks and not server.admission.connection_counts


def test_tls_rejects_unverified_contexts():
    insecure = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    insecure.check_hostname = False
    insecure.verify_mode = ssl.CERT_NONE
    with pytest.raises(ValueError):
        TLSMessageServer(insecure, TransportConfig("test"), {"0" * 64}, None)


@pytest.mark.asyncio
async def test_durable_followers_sync_only_valid_extensions_from_pinned_publisher(
    certificates, tmp_path
):
    from dubchain.core.blockchain import Blockchain
    from dubchain.core.consensus import ConsensusConfig
    from dubchain.core.ledger import DurableLedger
    from dubchain.network.replication import LedgerProtocol, synchronize

    chain = Blockchain(ConsensusConfig(min_block_interval=0, max_difficulty=8))
    genesis = chain.create_genesis_block("genesis", 1000000)
    publisher = DurableLedger(tmp_path / "publisher.db", "test", genesis, chain.config)
    follower = DurableLedger(tmp_path / "follower.db", "test", genesis, chain.config)
    server_ssl, client_ssl, fingerprint = contexts(certificates)
    config = TransportConfig("test")
    server = TLSMessageServer(
        server_ssl, config, {certificates["alice"][2]}, LedgerProtocol(publisher)
    )
    host, port = await server.start()
    try:
        assert publisher.append_block(chain.mine_block("miner"))
        assert publisher.append_block(chain.mine_block("miner"))
        async with await SecureConnection.connect(
            host, port, client_ssl, config, fingerprint
        ) as connection:
            progress = await synchronize(
                connection, follower, fingerprint, max_blocks=1
            )
            assert progress == {"imported": 1, "caught_up": False, "height": 1}
            progress = await synchronize(
                connection, follower, fingerprint, max_blocks=1
            )
            assert progress["caught_up"] and progress["imported"] == 1
            assert follower.info()["head_hash"] == publisher.info()["head_hash"]
            assert follower.balance("miner") == publisher.balance("miner")
            with pytest.raises(ValueError, match="publisher"):
                await synchronize(connection, follower, "0" * 64)
        follower.close()
        follower = DurableLedger(
            tmp_path / "follower.db", "test", genesis, chain.config
        )
        assert follower.info()["head_hash"] == publisher.info()["head_hash"]
    finally:
        await server.stop()
        publisher.close()
        follower.close()


@pytest.mark.asyncio
async def test_replication_rejects_forks_and_unauthorized_publication(
    certificates, tmp_path
):
    from dubchain.core.blockchain import Blockchain
    from dubchain.core.codec import encode, decode
    from dubchain.core.consensus import ConsensusConfig
    from dubchain.core.ledger import DurableLedger, LedgerConflict
    from dubchain.network.replication import LedgerProtocol, synchronize

    chain = Blockchain(ConsensusConfig(min_block_interval=0, max_difficulty=8))
    genesis = chain.create_genesis_block("genesis", 1000000)
    publisher = DurableLedger(tmp_path / "publisher.db", "test", genesis, chain.config)
    follower = DurableLedger(tmp_path / "follower.db", "test", genesis, chain.config)
    assert publisher.append_block(chain.mine_block("miner-A"))
    other = Blockchain(chain.config)
    other.initialize_genesis(genesis)
    assert follower.append_block(other.mine_block("miner-B"))
    before = follower.info()
    server_ssl, client_ssl, fingerprint = contexts(certificates)
    config = TransportConfig("test")
    protocol = LedgerProtocol(publisher)
    server = TLSMessageServer(server_ssl, config, {certificates["alice"][2]}, protocol)
    host, port = await server.start()
    try:
        async with await SecureConnection.connect(
            host, port, client_ssl, config, fingerprint
        ) as connection:
            with pytest.raises(LedgerConflict, match="Divergent"):
                await synchronize(connection, follower, fingerprint)
            await connection.send(encode({"type": "submit_block", "value": {}}))
            assert (
                decode(await connection.receive())["error"]
                == "publication_not_authorized"
            )
        assert follower.info() == before
    finally:
        await server.stop()
        publisher.close()
        follower.close()


@pytest.mark.asyncio
async def test_stalled_handshake_consumes_bounded_admission_and_releases_capacity(
    certificates,
):
    server_ssl, client_ssl, fingerprint = contexts(certificates)

    async def handler(peer, message):
        return message

    config = TransportConfig("test", max_connections=1, timeout=0.5)
    server = TLSMessageServer(server_ssl, config, {certificates["alice"][2]}, handler)
    host, port = await server.start()
    first_reader, first_writer = await asyncio.open_connection(host, port)
    second_writer = None
    try:
        async with asyncio.timeout(1):
            while not server._pending_sockets:
                await asyncio.sleep(0)
        assert len(server._tasks) == 1
        assert server.admission.connection_counts == {"127.0.0.1": 1}
        second_reader, second_writer = await asyncio.open_connection(host, port)
        assert await asyncio.wait_for(second_reader.read(), 0.4) == b""
        assert len(server._tasks) <= 1
        assert await asyncio.wait_for(first_reader.read(), 2) == b""
        async with asyncio.timeout(1):
            while server.admission.connection_counts:
                await asyncio.sleep(0)
        async with await SecureConnection.connect(
            host, port, client_ssl, config, fingerprint
        ) as client:
            await client.send(b"recovered")
            assert await client.receive() == b"recovered"
    finally:
        first_writer.close()
        await first_writer.wait_closed()
        if second_writer is not None:
            second_writer.close()
            await second_writer.wait_closed()
        await server.stop()
    assert not server._tasks and not server._pending_sockets
    assert not server.admission.connection_counts


@pytest.mark.asyncio
async def test_stop_closes_pending_handshake_without_waiting_for_timeout(certificates):
    server_ssl, _, _ = contexts(certificates)

    async def handler(peer, message):
        return message

    server = TLSMessageServer(
        server_ssl,
        TransportConfig("test", timeout=10),
        {certificates["alice"][2]},
        handler,
    )
    host, port = await server.start()
    reader, writer = await asyncio.open_connection(host, port)
    try:
        async with asyncio.timeout(1):
            while not server._pending_sockets:
                await asyncio.sleep(0)
        await asyncio.wait_for(server.stop(), 1)
        assert await asyncio.wait_for(reader.read(), 1) == b""
        assert not server._tasks and not server._pending_sockets
        assert not server.admission.connection_counts
    finally:
        writer.close()
        await writer.wait_closed()
        await server.stop()


@pytest.mark.asyncio
async def test_concurrent_start_cannot_orphan_a_listener(certificates):
    server_ssl, _, _ = contexts(certificates)

    async def handler(peer, message):
        return message

    server = TLSMessageServer(
        server_ssl, TransportConfig("start-race"), {certificates["alice"][2]}, handler
    )
    try:
        results = await asyncio.gather(
            server.start(), server.start(), return_exceptions=True
        )
        assert sum(isinstance(result, RuntimeError) for result in results) == 1
        assert sum(isinstance(result, tuple) for result in results) == 1
    finally:
        await server.stop()
    assert server.server is None and server._accept_task is None
