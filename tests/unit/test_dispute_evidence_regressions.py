"""Dispute input must prove signed transitions against trusted channel context."""

from copy import deepcopy
import time

from dubchain.crypto.signatures import PrivateKey
from dubchain.state_channels.channel_protocol import (
    ChannelConfig,
    ChannelId,
    StateChannel,
    StateUpdate,
    StateUpdateType,
)
from dubchain.state_channels.dispute_resolution import (
    DisputeConfig,
    DisputeEvidence,
    DisputeManager,
    EvidenceType,
    EvidenceValidator,
    OnChainContract,
)


def context():
    keys = {name: PrivateKey.generate() for name in ("alice", "bob")}
    public = {name: key.get_public_key() for name, key in keys.items()}
    channel = StateChannel(ChannelId.generate(), ChannelConfig(min_deposit=1))
    assert channel.create_channel(list(keys), dict.fromkeys(keys, 100), public)
    assert channel.open_channel()
    update = StateUpdate(
        "one",
        channel.channel_id,
        1,
        StateUpdateType.TRANSFER,
        list(keys),
        {"sender": "alice", "recipient": "bob", "amount": 10},
        int(time.time()),
        nonce=1,
    )
    for name, key in keys.items():
        update.add_signature(name, key.sign(update.get_hash()))
    evidence = DisputeEvidence(
        "proof",
        str(channel.channel_id),
        "alice",
        EvidenceType.STATE_UPDATE,
        {
            "update": update.to_dict(),
            "state_hash": update.get_hash().hex(),
            "nonce": 1,
            "participants": list(keys),
        },
        int(time.time()),
    )
    return channel.get_latest_state(), public, evidence


def test_state_proof_requires_trusted_keys_and_rejects_tampering():
    state, keys, evidence = context()
    validator = EvidenceValidator(DisputeConfig())
    assert not validator.validate_evidence(evidence)
    validator.register_channel_context(state, keys)
    assert validator.validate_evidence(evidence)
    for field, value in [
        ("nonce", 2),
        ("state_hash", "0" * 64),
        ("participants", ["mallory", "bob"]),
    ]:
        forged = deepcopy(evidence)
        forged.evidence_data[field] = value
        assert not validator.validate_evidence(forged)
    forged = deepcopy(evidence)
    forged.evidence_data["update"]["state_data"]["amount"] = 99
    assert not validator.validate_evidence(forged)
    forged = deepcopy(evidence)
    forged.submitter = "outsider"
    assert not validator.validate_evidence(forged)


def test_dispute_submission_binds_channel_and_owns_evidence_snapshot():
    state, keys, evidence = context()
    manager = DisputeManager(DisputeConfig())
    manager.resolver.evidence_validator.register_channel_context(state, keys)
    dispute = manager.create_dispute(str(state.channel_id), "alice")
    assert manager.submit_evidence(dispute, evidence)
    evidence.evidence_data["nonce"] = 999
    assert manager.get_dispute(dispute).evidence[0].evidence_data["nonce"] == 1
    other = manager.create_dispute("other-channel", "alice")
    assert not manager.submit_evidence(other, evidence)
    assert dispute != manager.create_dispute(str(state.channel_id), "alice")


def test_unintegrated_contract_never_claims_settlement_success():
    _, _, evidence = context()
    contract = OnChainContract("0x" + "0" * 40)
    assert not contract.submit_evidence("dispute", evidence)
    assert contract.resolve_dispute("dispute")["status"] == "failed"


def test_fraud_detection_does_not_treat_successive_updates_as_equivocation():
    from dubchain.state_channels.dispute_resolution import FraudDetector

    detector = FraudDetector(DisputeConfig())
    assert not detector._states_conflict(
        {"nonce": 1, "state_hash": "a" * 64}, {"nonce": 2, "state_hash": "b" * 64}
    )
    assert detector._states_conflict(
        {"nonce": 1, "state_hash": "a" * 64}, {"nonce": 1, "state_hash": "b" * 64}
    )
    assert not detector._states_conflict(
        {"nonce": True, "state_hash": "a" * 64}, {"nonce": True, "state_hash": "b" * 64}
    )
