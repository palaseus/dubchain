"""Adversarial checks for peer proof, AEAD and admission invariants."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from dubchain.crypto.signatures import PrivateKey
from dubchain.network.peer import PeerInfo
from dubchain.network.security import (
    DDoSProtection,
    MessageEncryption,
    PeerAuthenticator,
    SecurityConfig,
)


def identity(name="alice"):
    key = PrivateKey.generate()
    return key, PeerInfo(name, "127.0.0.1", 8080, key.get_public_key())


@pytest.mark.parametrize("encoding", ["object", "bytes", "hex"])
def test_authentication_requires_a_pinned_key_and_single_use_proof(encoding):
    private, peer = identity()
    auth = PeerAuthenticator(SecurityConfig())
    challenge = auth.issue_challenge(peer)
    proof = auth.sign_challenge(peer.peer_id, challenge, private)
    if encoding == "bytes":
        proof = proof.to_bytes()
    elif encoding == "hex":
        proof = proof.to_hex()
    assert not auth.is_peer_authenticated(peer.peer_id)
    assert auth.authenticate_peer(peer, challenge, proof)
    assert auth.is_peer_authenticated(peer.peer_id)
    assert not auth.authenticate_peer(peer, challenge, proof)
    auth.revoke_peer(peer.peer_id)
    assert not auth.is_peer_authenticated(peer.peer_id)


@pytest.mark.parametrize(
    "attack",
    [
        "wrong_key",
        "changed_challenge",
        "changed_identity",
        "replaced_key",
        "missing_signature",
    ],
)
def test_authentication_rejects_forged_and_misbound_responses(attack):
    private, peer = identity()
    auth = PeerAuthenticator(SecurityConfig())
    challenge = auth.issue_challenge(peer)
    proof = auth.sign_challenge(peer.peer_id, challenge, private)
    if attack == "wrong_key":
        proof = auth.sign_challenge(peer.peer_id, challenge, PrivateKey.generate())
    elif attack == "changed_challenge":
        challenge = b"x" * 32
    elif attack == "changed_identity":
        peer.peer_id = "mallory"
    elif attack == "replaced_key":
        peer.public_key = PrivateKey.generate().get_public_key()
    else:
        proof = None
    assert not auth.authenticate_peer(peer, challenge, proof)
    assert not auth.is_peer_authenticated(peer.peer_id)


def test_challenge_expiry_and_capacity():
    private, peer = identity()
    auth = PeerAuthenticator(SecurityConfig(max_tracked_peers=1, challenge_ttl=1))
    with patch("dubchain.network.security.time.monotonic", return_value=100):
        challenge = auth.issue_challenge(peer)
        with pytest.raises(ValueError, match="capacity"):
            auth.issue_challenge(identity("bob")[1])
    with patch("dubchain.network.security.time.monotonic", return_value=102):
        assert not auth.authenticate_peer(
            peer, challenge, auth.sign_challenge(peer.peer_id, challenge, private)
        )
        assert auth.issue_challenge(identity("bob")[1])


@pytest.mark.parametrize(
    "attack", ["ciphertext", "nonce", "header", "truncated", "wrong_key", "context"]
)
def test_aead_rejects_modification_wrong_keys_and_context(attack):
    cipher = MessageEncryption(SecurityConfig())
    key = cipher.generate_key()
    message = cipher.encrypt_message(b"secret payload", key, b"network-A")
    context = b"network-A"
    if attack in {"ciphertext", "nonce", "header"}:
        position = {"ciphertext": -1, "nonce": len(cipher.HEADER), "header": 0}[attack]
        modified = bytearray(message)
        modified[position] ^= 1
        message = bytes(modified)
    elif attack == "truncated":
        message = message[:20]
    elif attack == "wrong_key":
        key = cipher.generate_key()
    else:
        context = b"network-B"
    with pytest.raises(ValueError):
        cipher.decrypt_message(message, key, context)


def test_randomized_encryption_bounded_payload_and_short_key_rejection():
    cipher = MessageEncryption(SecurityConfig(max_message_size=5))
    key = cipher.generate_key()
    first = cipher.encrypt_message(b"hello", key)
    second = cipher.encrypt_message(b"hello", key)
    assert first != second
    assert cipher.decrypt_message(first, key) == b"hello"
    with pytest.raises(ValueError):
        cipher.encrypt_message(b"hello!", key)
    with pytest.raises(ValueError):
        cipher.encrypt_message(b"hello", b"password")
    with pytest.raises(ValueError):
        cipher.decrypt_message(b"x" * 100, key)


def test_admission_is_atomic_under_concurrent_load_and_releases_capacity():
    limiter = DDoSProtection(
        SecurityConfig(max_connections_per_ip=3, connection_rate_limit=100)
    )
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(
            pool.map(lambda _: limiter.acquire_connection("127.0.0.1"), range(100))
        )
    assert sum(results) == 3
    for _ in range(4):
        limiter.release_connection("127.0.0.1")
    assert not limiter.connection_counts
    assert limiter.acquire_connection("127.0.0.1")


def test_rate_limits_record_attempts_and_tracking_is_bounded():
    limiter = DDoSProtection(
        SecurityConfig(connection_rate_limit=1 / 60, max_tracked_peers=1)
    )
    with patch("dubchain.network.security.time.monotonic", return_value=100):
        assert limiter.check_rate_limit("127.0.0.1")
        assert not limiter.check_rate_limit("127.0.0.1")
        assert not limiter.check_rate_limit("127.0.0.2")
        assert len(limiter.rate_limits) == 1
    with patch("dubchain.network.security.time.monotonic", return_value=161):
        assert limiter.check_rate_limit("127.0.0.2")
        assert len(limiter.rate_limits) == 1
