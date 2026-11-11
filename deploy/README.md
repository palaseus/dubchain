# Managed node operation

The managed runtime supports an embedded durable ledger, an authenticated private
HTTP service, and replication between enrolled nodes over public networks.
Node membership uses mutual TLS and certificate fingerprints. One publisher owns
the canonical append-only chain; followers validate and commit its extensions.
Forks and publisher rollback are refused. Failover requires operator fencing and
explicit reconciliation; there is no automatic permissionless fork choice.

The supported deployment profile consists of the durable ledger, managed HTTP
API and enrolled TLS replication. Experimental bridge, permissionless consensus,
on-chain channel settlement and sharding integrations are outside this runtime.
Production operators provision their own PKI, secrets, host access controls and
backup retention, and rehearse recovery with their actual infrastructure.

## Initialize a private service

Use Python 3.11+ and install `.[service]` from the repository root. Copy
[node.example.toml](node.example.toml) into a private configuration directory.
Paths in the TOML file resolve relative to its location.

```bash
python -m pip install -e ".[service]"
python -m dubchain.node init-genesis --output deploy/genesis.json --recipient YOUR_PUBLIC_ADDRESS
python -m dubchain.node serve deploy/node.example.toml
```

Before starting, inject a random API token through the environment variable named
by `http.token_env` (default `DUBCHAIN_API_TOKEN`). Provision at least 32 random
characters through your secret manager. Do not put it in the TOML file, shell
history, logs or Git. Restart the service to rotate its operator token.

The database is created with owner-only permissions and WAL/FULL durability.
Existing databases with group/world access are rejected. Run one process per
ledger database; a competing writer produces an explicit stale-state conflict.
Retain the genesis file, consensus settings and network ID with your backups.
Changing any of them causes startup to fail rather than reinterpret existing data.

## HTTP contract

All routes except `/health/live` require `Authorization: Bearer <operator token>`.

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Ledger availability and follower synchronization |
| GET | `/v1/info` | Network identity and canonical head |
| GET | `/v1/balance?address=...` | Confirmed balance |
| GET | `/v1/blocks/{height}` | Complete block wire object |
| GET | `/v1/mempool` | Local durable pending transactions |
| POST | `/v1/transactions` | Validate and persist a fully signed transaction |
| POST | `/v1/blocks` | Validate and persist a complete extending block |

Use `application/json` for submissions and the objects from
`dubchain.core.codec`. A 202 response means durable local acceptance, not network
finality. Followers reject write routes. Private keys and server-side wallet
signing are not exposed. Requests have size, body deadline, rate and concurrency
limits; proxy headers are not trusted. Public HTTP binds require an HTTPS
certificate and key in `[http]`; the default binds only to loopback.

## Enroll network nodes

Provision each node with its own certificate and private key, a trusted CA, and
an explicit allowlist of client certificate SHA256 fingerprints. Use TLS client
and server authentication certificate usages and a SAN matching the publisher
hostname. Node TLS requires version 1.3 and client hostname verification.
Fingerprint values are lowercase SHA256 hex over the DER certificate, without
colon separators. Keep certificate private keys owner-readable only.

Distribute the exact genesis file, network ID and consensus settings. Enable the
`[peers]` section and set the enrolled fingerprints. Followers additionally set
`role = "follower"` and the publisher hostname, port and fingerprint. Their HTTP
readiness fails until synchronization succeeds and fails again after a detected
synchronization error. Replication is bounded to 100 verified blocks per batch.
The managed peer profile caps binary block size at 64 KiB for bounded JSON frames.

Only the publisher's authenticated operator HTTP API publishes new state.
The peer listener serves replication requests; remote mutation is denied by
default. Restrict listener access and handshake rates at the host firewall or
load balancer as well as enforcing application connection limits.

## Recovery and shutdown

Send SIGTERM for graceful HTTP draining, replication cancellation, TLS shutdown
and SQLite closure. The runtime owns signal handling so cleanup completes before
exit. Create a consistent snapshot while the node is running:

```bash
python -m dubchain.node backup /var/lib/dubchain/node.db /secure/backups/node-snapshot.db
```

The output directory must already exist. The command uses SQLite's online backup
API, checks SQLite integrity, and atomically publishes an owner-only file. It
refuses to overwrite an existing backup. Protect and retain backups separately
from the node; rehearse restoration before relying on them. Do not copy the main
database file while ignoring its WAL. Restore into an offline node, retain matching
network metadata, then start it and let it replay and verify stored blocks.
Corrupt blocks, invalid pending transactions and incompatible metadata stop startup.

For publisher failover, stop and fence the old publisher, reconcile the canonical
history, enroll the replacement certificate, update follower configuration and
restart. Divergent histories require explicit operator resolution; the service
never silently replaces committed balances with a remote fork.

## Verification

```bash
python -m pip install -e ".[dev,api]"
python scripts/check_managed_runtime.py
```

The managed gate passed **92 checks**, included in the **4,206 passing unit
tests**. The full suite passed **4,610 tests**, with **86 documented skips** and
zero failures or errors. Package artifacts and the installed dependency audit
also passed. The gate includes online backup and restore, pre-handshake admission
and two separate node processes exchanging signed state.
The gate covers real TLS exchange and rejection, signed-state replay, durable
restart, failed commits, authentication/revocation, request limits and actual
node process shutdown/restart, follower readiness during publisher outages, and
replicated balances after both nodes restart. See [testing scope](../docs/testing/README.md).
