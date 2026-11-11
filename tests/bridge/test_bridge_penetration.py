"""Adversarial exercises of real boundaries, not simulated penetration scores.

These checks run locally. They do not certify deployed chain contracts or measure
resistance to attacks against live public infrastructure.
"""

import hashlib
from unittest.mock import Mock

import httpx
import pytest

from dubchain.api.rest.app import ServiceLimits, create_app
from dubchain.bridge.universal import (
    UniversalBridge,
    ChainType,
    TokenType,
    UniversalTransaction,
    UniversalAddress,
)
from dubchain.bridge.validators import BridgeValidatorNetwork, ValidatorConfig
from dubchain.core.blockchain import Blockchain
from dubchain.core.codec import decode
from dubchain.core.ledger import DurableLedger
from dubchain.crypto.signatures import PrivateKey
from dubchain.crypto.verification import hash_bytes
from dubchain.errors import BridgeError
from dubchain.network.security import MessageEncryption, SecurityConfig


@pytest.fixture
def core_service(tmp_path):
    chain = Blockchain()
    genesis = chain.create_genesis_block("genesis", 1000000)
    with DurableLedger(tmp_path / "node.db", "security-test", genesis) as ledger:
        token = "test-only-adversarial-token-" * 2
        yield create_app(ledger, token, ServiceLimits(max_body_size=128)), ledger, token


@pytest.mark.asyncio
async def test_authentication_payload_limits_and_injection_do_not_modify_ledger(
    core_service,
):
    app, ledger, token = core_service
    before = ledger.info()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        assert (await client.post("/v1/blocks", json={})).status_code == 401
        headers = {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
        }
        for body in (
            b'{"header":{},"header":{}}',
            b'__import__("os").system("false")',
            b'{"amount":NaN}',
        ):
            assert (
                await client.post("/v1/blocks", headers=headers, content=body)
            ).status_code == 422
        assert (
            await client.post("/v1/blocks", headers=headers, content=b"x" * 129)
        ).status_code == 413
        assert (
            await client.post("/wallets", headers=headers, json={})
        ).status_code == 404
    assert ledger.info() == before


def test_unconfigured_cross_chain_execution_never_calls_fund_movement():
    bridge = UniversalBridge()
    source, target = Mock(), Mock()
    bridge.register_chain(ChainType.ETHEREUM, source)
    bridge.register_chain(ChainType.BITCOIN, target)
    with pytest.raises(BridgeError):
        bridge.execute_cross_chain_transfer(
            {
                "from_chain": ChainType.ETHEREUM,
                "to_chain": ChainType.BITCOIN,
                "amount": 1,
                "from_address": "sender",
                "to_address": "receiver",
            }
        )
    source.lock_tokens.assert_not_called()
    target.release_tokens.assert_not_called()


def test_forged_and_changed_ballots_never_reach_consensus():
    network = BridgeValidatorNetwork(ValidatorConfig(min_stake=1, max_stake=100))
    keys = {f"v{i}": PrivateKey.generate() for i in range(4)}
    for name, key in keys.items():
        assert network.register_validator(name, key.get_public_key().to_hex(), 10)
        assert network.activate_validator(name)
    proposal = UniversalTransaction(
        "candidate",
        UniversalAddress(ChainType.ETHEREUM, "sender"),
        UniversalAddress(ChainType.BITCOIN, "receiver"),
        1,
        TokenType.NATIVE,
    )
    pid = network.propose_transaction(proposal, "v0")
    for name in keys:
        message = network.consensus.signing_message(pid, name, True)
        forged = PrivateKey.generate().sign(message).to_hex()
        assert not network.vote_on_proposal(pid, name, True, forged)
        correct = keys[name].sign(message).to_hex()
        assert not network.vote_on_proposal(pid, name, False, correct)
    status = network.consensus.get_proposal_status(pid)
    assert status["total_votes"] == 0 and not status["consensus_reached"]


def test_modified_ciphertexts_and_wrong_keys_never_release_plaintext():
    encryption = MessageEncryption(SecurityConfig())
    key = encryption.generate_key()
    ciphertext = encryption.encrypt_message(b"protected", key, b"chain-A")
    modified = bytearray(ciphertext)
    modified[-1] ^= 1
    for payload, used_key, context in (
        (bytes(modified), key, b"chain-A"),
        (ciphertext, encryption.generate_key(), b"chain-A"),
        (ciphertext, key, b"chain-B"),
    ):
        with pytest.raises(ValueError):
            encryption.decrypt_message(payload, used_key, context)


def test_real_signature_tampering_and_wire_ambiguity_are_rejected():
    key = PrivateKey.generate()
    signature = key.sign(b"original")
    assert key.get_public_key().verify(signature, b"original")
    assert not key.get_public_key().verify(signature, b"changed")
    assert not PrivateKey.generate().get_public_key().verify(signature, b"original")
    assert hash_bytes(b"abc") == hashlib.sha256(b"abc").digest()
    with pytest.raises(ValueError):
        hash_bytes(b"abc", "invented-hash")
    for payload in (b'{"x":1,"x":2}', b'{"x":Infinity}', b"\xff"):
        with pytest.raises(ValueError):
            decode(payload)
