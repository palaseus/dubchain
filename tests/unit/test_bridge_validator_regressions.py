"""Validator ballots must prove identity and an approval quorum."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest

from dubchain.bridge.universal import (
    UniversalTransaction,
    UniversalAddress,
    ChainType,
    TokenType,
)
from dubchain.bridge.validators import BridgeValidatorNetwork, ValidatorConfig
from dubchain.crypto.signatures import PrivateKey


def network():
    config = ValidatorConfig(min_stake=1, max_stake=100)
    node = BridgeValidatorNetwork(config)
    keys = {f"validator-{i}": PrivateKey.generate() for i in range(4)}
    for name, key in keys.items():
        assert node.register_validator(name, key.get_public_key().to_hex(), 10)
        assert node.activate_validator(name)
    return node, keys


def proposal(node, keys):
    transaction = UniversalTransaction(
        "tx",
        UniversalAddress(ChainType.ETHEREUM, "sender"),
        UniversalAddress(ChainType.BITCOIN, "recipient"),
        1,
        TokenType.NATIVE,
    )
    return node.propose_transaction(transaction, next(iter(keys)))


def vote(node, keys, pid, name, choice):
    message = node.consensus.signing_message(pid, name, choice)
    return node.vote_on_proposal(pid, name, choice, keys[name].sign(message).to_hex())


def test_only_verified_approval_quorum_can_approve():
    node, keys = network()
    pid = proposal(node, keys)
    names = list(keys)
    assert vote(node, keys, pid, names[0], True)
    assert vote(node, keys, pid, names[1], True)
    assert vote(node, keys, pid, names[2], False)
    state = node.consensus.get_proposal_status(pid)
    assert state["status"] == "pending" and state["required_votes"] == 3
    state["votes"].clear()
    assert node.consensus.get_proposal_status(pid)["total_votes"] == 3
    assert vote(node, keys, pid, names[3], True)
    assert node.consensus.get_proposal_status(pid)["status"] == "approved"
    assert not vote(node, keys, pid, names[0], True)


def test_wrong_keys_changed_votes_and_cross_proposal_replay_are_rejected():
    node, keys = network()
    first, second = proposal(node, keys), proposal(node, keys)
    name = next(iter(keys))
    signature = (
        keys[name].sign(node.consensus.signing_message(first, name, True)).to_hex()
    )
    assert not node.vote_on_proposal(second, name, True, signature)
    assert not node.vote_on_proposal(first, name, False, signature)
    assert not node.vote_on_proposal(first, name, True, "00" * 64)
    assert not node.vote_on_proposal(first, name, 1, signature)
    assert node.vote_on_proposal(first, name, True, signature)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: node.vote_on_proposal(first, name, True, signature), range(16)
            )
        )
    assert not any(results)


def test_membership_is_snapshotted_and_invalid_registration_is_rejected():
    node, keys = network()
    pid = proposal(node, keys)
    extra = PrivateKey.generate()
    assert node.register_validator("extra", extra.get_public_key().to_hex(), 10)
    assert node.activate_validator("extra")
    assert node.consensus.get_proposal_status(pid)["required_votes"] == 3
    with pytest.raises(ValueError):
        node.consensus.signing_message(pid, "extra", True)
    assert not node.register_validator("invalid", "garbage", 10)
    assert not node.register_validator(
        "duplicate-key", next(iter(keys.values())).get_public_key().to_hex(), 10
    )
    assert not node.register_validator(
        "wrong-stake", PrivateKey.generate().get_public_key().to_hex(), True
    )


def test_emergency_control_requires_signed_epoch_bound_quorum():
    node, keys = network()
    names = list(keys)
    assert not node.request_emergency_pause(names[0], "attack")
    assert not node.emergency_manager._actions
    assert not node.emergency_manager._ballots.active_proposals
    signatures = {}
    for name in names[:3]:
        message = node.emergency_manager.signing_message(name, "pause", "attack")
        signatures[name] = keys[name].sign(message).to_hex()
        assert node.request_emergency_pause(name, "attack", signatures[name])
    assert node.emergency_manager.is_emergency_paused()
    assert not node.request_emergency_resume(names[0], signatures[names[0]])
    for name in names[:3]:
        message = node.emergency_manager.signing_message(name, "resume")
        assert node.request_emergency_resume(name, keys[name].sign(message).to_hex())
    assert not node.emergency_manager.is_emergency_paused()
    assert not node.request_emergency_pause(names[0], "attack", signatures[names[0]])


def test_expired_proposals_do_not_accept_votes():
    node, keys = network()
    pid = proposal(node, keys)
    name = next(iter(keys))
    created = node.consensus.get_proposal_status(pid)["created_at"]
    with patch(
        "dubchain.bridge.validators.network.time.time", return_value=created + 301
    ):
        assert not vote(node, keys, pid, name, True)
    assert node.consensus.get_proposal_status(pid)["status"] == "expired"
