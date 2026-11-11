# Networking

The current networking API provides outbound asyncio TCP peers, a connection
registry, bounded gossip storage and a local topology registry. Transport is
plaintext; authentication, secure transport, distributed interoperability and
full anti-entropy synchronization remain integration work.

## Connect and send

This example needs a reachable server speaking DubChain's four-byte length-prefixed
framing protocol; it is not an HTTP or WebSocket client.

```python
import asyncio
from dubchain.network import Peer, PeerInfo

async def main():
    peer = Peer(PeerInfo(peer_id="remote", address="127.0.0.1", port=8080, public_key=""))
    try:
        if not await peer.connect(timeout=5):
            raise ConnectionError("Peer connection failed")
        if not await peer.send_message({"type": "ping"}):
            raise ConnectionError("Message send failed")
    finally:
        await peer.disconnect()

# Run only when the remote framed TCP server is available:
# asyncio.run(main())
```

`ConnectionManager(ConnectionConfig(), node_id)` owns peer dialing, retry
accounting, callbacks and maintenance tasks. Await `start()` and always await
`stop()` during shutdown. `NetworkTopology(TopologyConfig())` records reported
connections; it does not open sockets. The older graph value object is named
`TopologyGraph`.

`GossipProtocol(GossipConfig(), node_id)` supports bounded storage, duplicate
checking, TTL expiry and hop-limited forwarding. Its encryption/compression flags
are transport preferences, not implemented cryptographic guarantees. Gossip
payloads must be validated by the consuming blockchain application.

See [detailed API contracts](../modules/network_channels.md) and
[transport regression tests](../../tests/unit/test_network_channel_regressions.py).
