# Peer transport and local state-channel APIs

`dubchain.network.peer.PeerInfo` uses the argument order `peer_id, address,
port, public_key`; use keyword arguments for fixtures and integrations.
`Peer(info, private_key=None)` owns one outbound asyncio TCP stream. Await
`connect(timeout=10)`, `send_message(bytes_or_json_value)`, `read_message()` and
`disconnect()`. Frames have a four-byte unsigned big-endian payload length,
followed by at most 1 MiB of payload. The reader handles fragmented frames and
closes the connection on an invalid length. `receive_message` records a message
already decoded by a transport. `authenticate`, `sync` and `ready` initiate local
lifecycle stages; they do not prove remote identity or complete chain sync.

`ConnectionManager(ConnectionConfig(), node_id, private_key=None)` owns a peer
registry, bounded pending queue, retry accounting, connection callbacks and
cancellable maintenance tasks. Await `start`, `connect_to_peer`, `send_message`,
`broadcast_message` and `stop`. Queue entries are unique by peer ID. Round-robin,
random, measured latency and accumulated-byte load selection are implemented.
Geographic/adaptive strategies currently use random selection; no geolocation
or adaptive optimizer is implied. Compression/encryption flags remain transport
preferences; TCP frames in this implementation are plaintext. Establish a secure
transport before transmitting sensitive data.

`GossipProtocol(GossipConfig(), node_id)` stores bounded messages and duplicate
history. Await `broadcast_message`, `handle_incoming_message`, `start` and `stop`.
TTL is elapsed time, independently of the forwarding hop limit. Incoming messages
are checked for size, expiry, duplicate IDs, future timestamps and configured
hop/TTL bounds. Forwarding advances a copy by one hop. These checks do not
authenticate gossip senders; applications must validate signed transactions and
blocks before adopting their contents.

`NetworkTopology(TopologyConfig())` is a local registry. `connect_peer` records a
transport-reported connection and `reconnect_failed_peers` queues candidates;
neither opens sockets. `ConnectionManager` performs actual TCP dialing. The
previous graph data object is available as `TopologyGraph`. Older record-based
connection managers/pools and the previous gossip implementation remain available
under explicit `Legacy*` names. They are separate interfaces.

`dubchain.state_channels.channel_protocol.StateChannel(ChannelId.generate(),
ChannelConfig())` implements a local signed balance ledger. Create it with
participant IDs, integer deposits and pinned public keys, then open it. Each
`StateUpdate` signs a domain-separated canonical JSON hash binding the channel,
participant list, sequence, timestamp, nonce, update type and transfer data. Updates
must advance exactly one sequence, conserve deposits and carry the configured
signature quorum plus signatures from every debited participant. Invalid updates
leave balances unchanged. Conditional time transfers cannot execute before their
target time. `get_latest_state` returns an independent snapshot.

`OffChainStateManager` manages local state records with caller-provided trusted
public keys. Its local state objects are mutable; expose snapshots rather than
sharing this manager across a trust boundary. Unsigned advanced states and redistributed or underfunded genesis states cannot be
imported, and remote conflict candidates are not automatically adopted. The
previous payment-record channel model and related helpers remain available under
`Legacy*` names. The local `ChannelManager` serializes validated updates using pinned keys and
records bounded audit events. Dispute evidence requires trusted prior state and
actual signatures; on-chain adjudication still requires a settlement backend. Close/freeze/expire are local lifecycle
markers, not on-chain settlement, adjudication or verified block-height expiry.

Verification:

```bash
python -m pytest tests/unit/test_network*.py tests/unit/test_state_channels*.py --timeout=30
```

The regression module includes actual localhost TCP framing, oversized frame
rejection, destination delivery, bounded gossip storage, signed-update tampering,
replay, wrong-key rejection and an unsigned-majority debit attempt. These tests
are not a production security audit or a distributed interoperability test.

## Managed TLS replication

The [managed runtime](../../deploy/README.md) uses
`network.tls_transport.TLSMessageServer` and `SecureConnection`, independently of
legacy plaintext peer and gossip interfaces. It enforces mutual TLS 1.3,
hostname verification, explicit certificate pins, network identity, frame limits,
connection admission before TLS negotiation, and handshake/read/write deadlines.

`network.replication.synchronize` imports bounded batches of complete signed
blocks from a pinned publisher. Every block is locally validated and committed
before acknowledgement. Divergent histories, publisher rollback, untrusted peers
and unauthorized peer mutation fail closed. Followers expose read-only HTTP
routes and lose readiness when synchronization fails. This is an enrolled,
single-publisher deployment profile with manual fenced failover.
