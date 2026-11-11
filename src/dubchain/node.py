"""Managed node entry point: durable private API and pinned TLS replication."""

import argparse
import asyncio
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import ipaddress
import logging
import os
from pathlib import Path
import signal
import ssl
import tomllib

from .core.blockchain import Blockchain
from .core.codec import block_from_dict, block_to_dict, decode, encode
from .core.consensus import ConsensusConfig
from .core.ledger import DurableLedger
from .network.replication import LedgerProtocol, synchronize
from .network.tls_transport import (
    SecureConnection,
    TLSMessageServer,
    TransportConfig,
    client_context,
    server_context,
)

logger = logging.getLogger(__name__)


def _section(document, name, allowed):
    value = document.get(name, {})
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"Unknown or invalid configuration in {name}")
    return value


def _port(value):
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError("Invalid port")
    return value


@dataclass(frozen=True)
class NodeSettings:
    database: Path
    genesis: Path
    network_id: str
    role: str
    consensus: ConsensusConfig
    http: dict
    peers: dict

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        with path.open("rb") as handle:
            document = tomllib.load(handle)
        if set(document) - {"node", "consensus", "http", "peers"}:
            raise ValueError("Unknown configuration section")
        node = _section(document, "node", {"database", "genesis", "network_id", "role"})
        consensus_values = _section(
            document, "consensus", ConsensusConfig.__dataclass_fields__
        )
        consensus = ConsensusConfig(**{"max_block_size": 65536, **consensus_values})
        # Consensus values are persisted and must agree on every node.
        for name, value in vars(consensus).items():
            if name != "max_difficulty_change" and type(value) is not int:
                raise ValueError(f"Consensus parameter {name} must be an integer")
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(f"Invalid consensus parameter {name}")
            import math

            if not math.isfinite(value):
                raise ValueError(f"Invalid consensus parameter {name}")
        if (
            not 1 <= consensus.min_difficulty <= consensus.max_difficulty <= 256
            or consensus.target_block_time <= 0
            or consensus.difficulty_adjustment_interval <= 0
            or consensus.max_difficulty_change < 1
        ):
            raise ValueError("Invalid consensus limits")
        role = node.get("role", "publisher")
        if role not in {"publisher", "follower"}:
            raise ValueError("Node role must be publisher or follower")
        network = node.get("network_id")
        if not isinstance(network, str) or not 1 <= len(network.encode()) <= 128:
            raise ValueError("Explicit bounded network ID is required")

        def resolve(value):
            if not isinstance(value, str) or not value:
                raise ValueError("Explicit file path required")
            return path.parent / value

        http = dict(
            _section(
                document,
                "http",
                {"enabled", "host", "port", "token_env", "tls_certificate", "tls_key"},
            )
        )
        http.setdefault("enabled", True)
        http.setdefault("host", "127.0.0.1")
        http["port"] = _port(http.get("port", 8080))
        http.setdefault("token_env", "DUBCHAIN_API_TOKEN")
        if type(http["enabled"]) is not bool:
            raise ValueError("HTTP enabled must be boolean")
        if (
            not isinstance(http["token_env"], str)
            or not http["token_env"].isidentifier()
        ):
            raise ValueError("Invalid API token environment variable")
        if bool(http.get("tls_certificate")) != bool(http.get("tls_key")):
            raise ValueError("Both HTTPS certificate and key are required")
        for name in ("tls_certificate", "tls_key"):
            if name in http:
                http[name] = str(resolve(http[name]))
        try:
            loopback = (
                http["host"] == "localhost"
                or ipaddress.ip_address(http["host"]).is_loopback
            )
        except ValueError as error:
            raise ValueError(
                "HTTP host must be a literal IP address or localhost"
            ) from error
        if http["enabled"] and not loopback and not http.get("tls_certificate"):
            raise ValueError("Public HTTP binding requires HTTPS certificate and key")
        peers = dict(
            _section(
                document,
                "peers",
                {
                    "ca",
                    "certificate",
                    "key",
                    "host",
                    "port",
                    "allowed_fingerprints",
                    "publisher_host",
                    "publisher_port",
                    "publisher_fingerprint",
                    "server_hostname",
                    "sync_interval",
                    "timeout",
                },
            )
        )
        if peers:
            for name in ("ca", "certificate", "key"):
                peers[name] = str(resolve(peers.get(name)))
            peers.setdefault("host", "127.0.0.1")
            peers["port"] = _port(peers.get("port", 8443))
            peers.setdefault("timeout", 10.0)
            peers.setdefault("sync_interval", 2.0)
            TransportConfig(network, timeout=peers["timeout"])
            if (
                type(peers["sync_interval"]) not in (int, float)
                or not 0.1 <= peers["sync_interval"] <= 300
            ):
                raise ValueError("Invalid synchronization interval")
            allowed = peers.get("allowed_fingerprints")
            if (
                not isinstance(allowed, list)
                or not allowed
                or len(allowed) > 1000
                or not all(
                    isinstance(value, str) and len(value) == 64 for value in allowed
                )
            ):
                raise ValueError(
                    "Explicit bounded peer certificate fingerprints required"
                )
            for value in allowed:
                if len(bytes.fromhex(value)) != 32:
                    raise ValueError("Invalid peer fingerprint")
            if consensus.max_block_size > 65536:
                raise ValueError(
                    "Managed peer profile requires max_block_size <= 65536 for bounded JSON frames"
                )
        if role == "follower":
            if (
                not peers
                or not isinstance(peers.get("publisher_host"), str)
                or not peers["publisher_host"]
                or not isinstance(peers.get("publisher_fingerprint"), str)
                or len(peers["publisher_fingerprint"]) != 64
            ):
                raise ValueError("Follower requires an explicit pinned publisher")
            if len(bytes.fromhex(peers["publisher_fingerprint"])) != 32:
                raise ValueError("Invalid publisher fingerprint")
            peers["publisher_port"] = _port(peers.get("publisher_port", 8443))
        if not http["enabled"] and not peers:
            raise ValueError("At least one listener is required")
        return cls(
            resolve(node.get("database")),
            resolve(node.get("genesis")),
            network,
            role,
            consensus,
            http,
            peers,
        )


async def serve(settings):
    with settings.genesis.open("rb") as handle:
        genesis = block_from_dict(decode(handle.read(4 * 1024 * 1024 + 1)))
    ledger = DurableLedger(
        settings.database, settings.network_id, genesis, settings.consensus
    )
    peer_server, replication_task = None, None
    replica = {"ready": settings.role == "publisher"}
    try:
        if settings.peers:
            peers = settings.peers
            transport = TransportConfig(settings.network_id, timeout=peers["timeout"])
            tls = server_context(peers["ca"], peers["certificate"], peers["key"])
            peer_server = TLSMessageServer(
                tls, transport, peers["allowed_fingerprints"], LedgerProtocol(ledger)
            )
            await peer_server.start(peers["host"], peers["port"])
            if settings.role == "follower":
                client = client_context(peers["ca"], peers["certificate"], peers["key"])

                async def replicate():
                    while True:
                        try:
                            async with await SecureConnection.connect(
                                peers["publisher_host"],
                                peers["publisher_port"],
                                client,
                                transport,
                                peers["publisher_fingerprint"].lower(),
                                peers.get("server_hostname"),
                            ) as connection:
                                result = await synchronize(
                                    connection,
                                    ledger,
                                    peers["publisher_fingerprint"].lower(),
                                )
                                replica["ready"] = result["caught_up"]
                        except Exception as error:
                            replica["ready"] = False
                            logger.warning(
                                "Publisher synchronization failed (%s)",
                                type(error).__name__,
                            )
                        await asyncio.sleep(peers["sync_interval"])

                replication_task = asyncio.create_task(replicate())
        if settings.http["enabled"]:
            import uvicorn
            from .api.rest.app import create_app

            token = os.environ.get(settings.http["token_env"])
            app = create_app(
                ledger,
                token,
                read_only=settings.role == "follower",
                readiness=lambda: replica["ready"],
            )

            class ManagedServer(uvicorn.Server):
                @contextmanager
                def capture_signals(self):
                    # Uvicorn normally re-raises SIGTERM after draining HTTP.
                    # Return to the node so TLS tasks and SQLite close first.
                    original = {
                        sig: signal.signal(sig, self.handle_exit)
                        for sig in (signal.SIGINT, signal.SIGTERM)
                    }
                    try:
                        yield
                    finally:
                        for sig, handler in original.items():
                            signal.signal(sig, handler)

            server = ManagedServer(
                uvicorn.Config(
                    app,
                    host=settings.http["host"],
                    port=settings.http["port"],
                    workers=1,
                    proxy_headers=False,
                    server_header=False,
                    access_log=False,
                    limit_concurrency=32,
                    timeout_keep_alive=5,
                    timeout_graceful_shutdown=15,
                    ssl_certfile=settings.http.get("tls_certificate"),
                    ssl_keyfile=settings.http.get("tls_key"),
                    ssl_ciphers="ECDHE+AESGCM:ECDHE+CHACHA20",
                )
            )
            await server.serve()
        else:
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, stop.set)
            await stop.wait()
    finally:
        if replication_task is not None:
            replication_task.cancel()
            with suppress(asyncio.CancelledError):
                await replication_task
        if peer_server is not None:
            await peer_server.stop()
        ledger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    initialize = subcommands.add_parser(
        "init-genesis",
        help="Create a genesis file once and distribute the exact file to all nodes",
    )
    initialize.add_argument("--output", type=Path, required=True)
    initialize.add_argument("--recipient", required=True)
    initialize.add_argument("--amount", type=int, default=1000000)
    backup = subcommands.add_parser("backup", help="Create a private consistent online ledger snapshot")
    backup.add_argument("database", type=Path)
    backup.add_argument("output", type=Path)
    run = subcommands.add_parser(
        "serve", help="Run a managed node using explicit TOML configuration"
    )
    run.add_argument("config", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "init-genesis":
        if not 0 < args.amount < 2**64 or not 0 < len(args.recipient.encode()) <= 256:
            parser.error("Invalid genesis allocation")
        chain = Blockchain()
        genesis = chain.create_genesis_block(args.recipient, args.amount)
        with args.output.open("xb") as handle:
            handle.write(encode(block_to_dict(genesis)))
        print(genesis.get_hash().to_hex())
    elif args.command == "backup":
        from .core.backup import backup_database

        print(backup_database(args.database, args.output))
    else:
        settings = NodeSettings.load(args.config)
        asyncio.run(serve(settings))


if __name__ == "__main__":
    main()
