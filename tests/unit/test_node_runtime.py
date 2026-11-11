"""Configuration rejection and a real service process restart/shutdown."""

import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import httpx
import pytest

from dubchain.core.blockchain import Blockchain
from dubchain.core.codec import block_to_dict, encode
from dubchain.node import NodeSettings


@pytest.fixture
def manifest(tmp_path):
    chain = Blockchain()
    genesis = chain.create_genesis_block("genesis", 1000000)
    (tmp_path / "genesis.json").write_bytes(encode(block_to_dict(genesis)))
    path = tmp_path / "node.toml"
    path.write_text("""[node]
database = "node.db"
genesis = "genesis.json"
network_id = "test-managed"
role = "publisher"
[http]
host = "127.0.0.1"
port = 8080
""")
    return path


def test_node_configuration_requires_explicit_safe_profile(manifest):
    settings = NodeSettings.load(manifest)
    assert settings.role == "publisher"
    assert settings.consensus.max_block_size == 65536
    assert settings.database == manifest.parent / "node.db"


@pytest.mark.parametrize(
    "change",
    [
        "public_plaintext",
        "unknown",
        "wrong_role",
        "follower_without_peer",
        "float_consensus",
        "invalid_port",
    ],
)
def test_invalid_node_configuration_is_rejected(manifest, change):
    value = manifest.read_text()
    if change == "public_plaintext":
        value = value.replace("127.0.0.1", "0.0.0.0")
    elif change == "unknown":
        value += "\n[unknown]\nvalue = 1\n"
    elif change == "wrong_role":
        value = value.replace("publisher", "administrator")
    elif change == "follower_without_peer":
        value = value.replace("publisher", "follower")
    elif change == "float_consensus":
        value += "\n[consensus]\nmax_transactions_per_block = 1.5\n"
    else:
        value = value.replace("port = 8080", "port = 0")
    manifest.write_text(value)
    with pytest.raises(ValueError):
        NodeSettings.load(manifest)


def test_real_node_process_serves_authenticates_stops_and_restarts(manifest):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    manifest.write_text(manifest.read_text().replace("port = 8080", f"port = {port}"))
    token = "test-only-node-runtime-token-" * 2
    environment = {**os.environ, "DUBCHAIN_API_TOKEN": token}
    root = Path(__file__).resolve().parents[2]
    for attempt in range(2):
        with (manifest.parent / f"process-{attempt}.log").open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "dubchain.node", "serve", str(manifest)],
                cwd=root,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            try:
                with httpx.Client(
                    base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=0.5
                ) as client:
                    deadline = time.monotonic() + 6
                    while True:
                        assert process.poll() is None, (
                            "Node exited before becoming live"
                        )
                        try:
                            response = client.get("/health/live")
                            if response.status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                        if time.monotonic() >= deadline:
                            pytest.fail(
                                "Node did not become live within startup deadline"
                            )
                        time.sleep(0.05)
                    assert client.get("/v1/info").status_code == 401
                    response = client.get(
                        "/v1/info", headers={"Authorization": "Bearer " + token}
                    )
                    assert response.status_code == 200
                    assert response.json()["network_id"] == "test-managed"
                    assert response.json()["block_height"] == 0
                process.send_signal(signal.SIGTERM)
                assert process.wait(timeout=5) == 0
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)


@pytest.mark.timeout(45)
def test_publisher_and_follower_processes_replicate_signed_state_and_recover(
    tmp_path, certificates
):
    from contextlib import ExitStack
    from dubchain.core.consensus import ConsensusConfig
    from dubchain.core.codec import transaction_to_dict
    from dubchain.crypto.signatures import PrivateKey

    def free_port():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]

    ports = {
        name: free_port()
        for name in ("publisher_http", "publisher_tls", "follower_http", "follower_tls")
    }
    assert len(set(ports.values())) == 4
    consensus = ConsensusConfig(
        max_block_size=65536, min_block_interval=0, max_difficulty=8
    )
    chain = Blockchain(consensus)
    genesis = chain.create_genesis_block("genesis", 1000000)
    (tmp_path / "genesis.json").write_bytes(encode(block_to_dict(genesis)))
    for role, identity, other in [
        ("publisher", "bob", "alice"),
        ("follower", "alice", "bob"),
    ]:
        cert, key, _ = certificates[identity]
        path = tmp_path / f"{role}.toml"
        path.write_text(
            f'''[node]
database = "{role}.db"
genesis = "genesis.json"
network_id = "process-replication"
role = "{role}"
[consensus]
max_difficulty = 8
min_block_interval = 0
[http]
port = {ports[role + "_http"]}
[peers]
ca = "{certificates["ca"]}"
certificate = "{cert}"
key = "{key}"
host = "127.0.0.1"
port = {ports[role + "_tls"]}
allowed_fingerprints = ["{certificates[other][2]}"]
'''
            + (
                f'''publisher_host = "127.0.0.1"
publisher_port = {ports["publisher_tls"]}
publisher_fingerprint = "{certificates["bob"][2]}"
sync_interval = 0.1
timeout = 1.0
'''
                if role == "follower"
                else ""
            )
        )

    token = "test-only-process-replication-token-" * 2
    environment = {**os.environ, "DUBCHAIN_API_TOKEN": token}
    processes = {}
    root = Path(__file__).resolve().parents[2]
    with ExitStack() as stack:
        clients = {
            role: stack.enter_context(
                httpx.Client(
                    base_url=f"http://127.0.0.1:{ports[role + '_http']}",
                    trust_env=False,
                    headers={"Authorization": "Bearer " + token},
                    timeout=0.5,
                )
            )
            for role in ("publisher", "follower")
        }

        def launch(role, attempt):
            output = stack.enter_context(
                (tmp_path / f"{role}-{attempt}.log").open("wb")
            )
            processes[role] = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "dubchain.node",
                    "serve",
                    str(tmp_path / f"{role}.toml"),
                ],
                cwd=root,
                env=environment,
                stdout=output,
                stderr=subprocess.STDOUT,
            )

        def until(predicate):
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                assert all(process.poll() is None for process in processes.values())
                try:
                    if predicate():
                        return
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            pytest.fail("Managed processes did not reach expected replicated state")

        def shutdown(role):
            processes[role].send_signal(signal.SIGTERM)
            assert processes[role].wait(timeout=5) == 0

        try:
            launch("publisher", 0)
            launch("follower", 0)
            until(
                lambda: all(
                    client.get("/health/ready").status_code == 200
                    for client in clients.values()
                )
            )
            miner, recipient = (
                PrivateKey.generate(),
                PrivateKey.generate().get_public_key().to_address(),
            )
            address = miner.get_public_key().to_address()
            first = chain.mine_block(address)
            assert (
                clients["publisher"]
                .post("/v1/blocks", json=block_to_dict(first))
                .status_code
                == 202
            )
            transaction = chain.create_transfer_transaction(miner, recipient, 1000, 10)
            assert (
                clients["publisher"]
                .post("/v1/transactions", json=transaction_to_dict(transaction))
                .status_code
                == 202
            )
            assert chain.add_transaction(transaction)
            second = chain.mine_block(address)
            assert (
                clients["publisher"]
                .post("/v1/blocks", json=block_to_dict(second))
                .status_code
                == 202
            )
            until(
                lambda: (
                    clients["follower"].get("/v1/info").json().get("head_hash")
                    == second.get_hash().to_hex()
                )
            )
            assert (
                clients["follower"]
                .get("/v1/balance", params={"address": recipient})
                .json()["balance"]
                == 1000
            )
            assert (
                clients["follower"]
                .post("/v1/blocks", json=block_to_dict(second))
                .status_code
                == 403
            )
            shutdown("publisher")
            processes.pop("publisher")
            until(lambda: clients["follower"].get("/health/ready").status_code == 503)
            shutdown("follower")
            processes.clear()
            launch("publisher", 1)
            launch("follower", 1)
            until(
                lambda: all(
                    client.get("/health/ready").status_code == 200
                    for client in clients.values()
                )
            )
            for client in clients.values():
                assert (
                    client.get("/v1/info").json()["head_hash"]
                    == second.get_hash().to_hex()
                )
                assert (
                    client.get("/v1/balance", params={"address": recipient}).json()[
                        "balance"
                    ]
                    == 1000
                )
            shutdown("follower")
            shutdown("publisher")
        finally:
            for process in processes.values():
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
