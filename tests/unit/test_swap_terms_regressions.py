"""Swap commitments bind every immutable term without leaking preimages."""

from dataclasses import replace
import hashlib

from dubchain.bridge.atomic_swap import AtomicSwapManager, SwapProposal, SwapValidator


def terms():
    return SwapProposal(
        "swap",
        "alice",
        "bob",
        "chain-a",
        "chain-b",
        "A",
        "B",
        100,
        200,
        hashlib.sha256(b"private-preimage").hexdigest(),
        3600,
        secret="private-preimage",
    )


def test_swap_hash_binds_chains_amounts_assets_and_deadline():
    original = terms()
    commitment = original.calculate_hash()
    for values in (
        {"source_chain": "other"},
        {"target_asset": "C"},
        {"timeout": 3601},
        {"secret_hash": "a" * 64},
        {"source_amount": 101},
    ):
        assert replace(original, **values).calculate_hash() != commitment
    assert (
        replace(original, initiator="ab", counterparty="c").calculate_hash()
        != replace(original, initiator="a", counterparty="bc").calculate_hash()
    )


def test_swap_preimage_is_redacted_and_invalid_numeric_terms_are_rejected():
    proposal = terms()
    assert proposal.secret not in repr(proposal)
    assert proposal.to_dict()["secret"] is None
    assert proposal.to_dict(include_secret=True)["secret"] == proposal.secret
    validator = SwapValidator()
    assert validator.validate_proposal(proposal)
    for values in (
        {"target_amount": 0.5},
        {"source_amount": True},
        {"timeout": True},
        {"secret_hash": "z" * 64},
    ):
        assert not validator.validate_proposal(replace(proposal, **values))


def test_swap_registry_refuses_duplicate_identity():
    import pytest

    manager = AtomicSwapManager()
    first = manager.create_swap("unique")
    with pytest.raises(ValueError):
        manager.create_swap("unique")
    assert manager.get_swap("unique") is first


def test_unverified_locks_and_unsigned_restored_execution_cannot_advance():
    import pytest
    from dubchain.bridge.atomic_swap import AtomicSwap

    swap = AtomicSwap()
    proposal = swap.create_proposal("alice", "bob", "a", "b", "A", "B", 10, 20)
    execution = swap.accept_proposal(proposal.proposal_id, "bob")
    assert not swap.lock_funds(proposal.proposal_id, "alice", "a" * 64)
    assert not execution.initiator_locked
    assert not swap.reveal_secret(proposal.proposal_id, proposal.secret)
    assert not swap.complete_swap(proposal.proposal_id)
    snapshot = swap.to_dict()
    snapshot["executions"][proposal.proposal_id]["initiator_locked"] = True
    with pytest.raises(ValueError, match="re-verification"):
        AtomicSwap.from_dict(snapshot)


def test_forged_receipt_terms_cannot_lock_funds():
    from dubchain.bridge.atomic_swap import AtomicSwap, LockReceipt

    class Backend:
        def verify_lock(self, proposal, party, txid):
            return LockReceipt(
                proposal.calculate_hash(),
                party,
                txid,
                proposal.source_chain,
                proposal.source_asset,
                proposal.source_amount + 1,
                proposal.counterparty,
                proposal.secret_hash,
                int(proposal.created_at + proposal.timeout - 1),
                6,
            )

    swap = AtomicSwap(verification_backend=Backend())
    proposal = swap.create_proposal("alice", "bob", "a", "b", "A", "B", 10, 20)
    execution = swap.accept_proposal(proposal.proposal_id, "bob")
    assert not swap.lock_funds(proposal.proposal_id, "alice", "a" * 64)
    assert not execution.initiator_locked
    assert not swap._receipts
