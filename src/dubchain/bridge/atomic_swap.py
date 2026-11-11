"""
Atomic swap implementation for DubChain.

This module provides atomic swap functionality for cross-chain transactions
including swap proposals, execution, and validation.
"""

import hashlib
import json
import secrets
import time
import threading
from copy import deepcopy
from functools import wraps
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Set, Tuple
from enum import Enum

from .bridge_types import (
    BridgeAsset,
    BridgeType,
    BridgeValidator,
    CrossChainTransaction,
)


class SwapStatus(Enum):
    """Atomic swap status."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    COMPLETED = "completed"
    EXPIRED = "expired"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class SwapProposal:
    """Atomic swap proposal."""

    proposal_id: str
    initiator: str
    counterparty: str
    source_chain: str
    target_chain: str
    source_asset: str
    target_asset: str
    source_amount: int
    target_amount: int
    secret_hash: str
    timeout: int
    status: str = "pending"  # pending, accepted, completed, expired, cancelled
    created_at: float = field(default_factory=time.time)
    accepted_at: Optional[float] = None
    completed_at: Optional[float] = None
    secret: Optional[str] = field(default=None, repr=False)
    initiator_tx_hash: Optional[str] = None
    counterparty_tx_hash: Optional[str] = None

    def is_expired(self) -> bool:
        """Check if proposal is expired."""
        return time.time() - self.created_at > self.timeout

    def calculate_hash(self) -> str:
        """Calculate proposal hash."""
        terms = {
            name: getattr(self, name)
            for name in (
                "proposal_id",
                "initiator",
                "counterparty",
                "source_chain",
                "target_chain",
                "source_asset",
                "target_asset",
                "source_amount",
                "target_amount",
                "secret_hash",
                "timeout",
                "created_at",
            )
        }
        payload = json.dumps(
            terms, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(b"DUBCHAIN-SWAP-PROPOSAL-1\0" + payload).hexdigest()

    def to_dict(self, include_secret=False) -> Dict[str, Any]:
        """Export public terms; reveal secret material only by explicit request."""
        return {
            "proposal_id": self.proposal_id,
            "initiator": self.initiator,
            "counterparty": self.counterparty,
            "source_chain": self.source_chain,
            "target_chain": self.target_chain,
            "source_asset": self.source_asset,
            "target_asset": self.target_asset,
            "source_amount": self.source_amount,
            "target_amount": self.target_amount,
            "secret_hash": self.secret_hash,
            "timeout": self.timeout,
            "status": self.status,
            "created_at": self.created_at,
            "accepted_at": self.accepted_at,
            "completed_at": self.completed_at,
            "secret": self.secret if include_secret else None,
            "initiator_tx_hash": self.initiator_tx_hash,
            "counterparty_tx_hash": self.counterparty_tx_hash,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SwapProposal":
        """Create from dictionary."""
        return cls(
            proposal_id=data["proposal_id"],
            initiator=data["initiator"],
            counterparty=data["counterparty"],
            source_chain=data["source_chain"],
            target_chain=data["target_chain"],
            source_asset=data["source_asset"],
            target_asset=data["target_asset"],
            source_amount=data["source_amount"],
            target_amount=data["target_amount"],
            secret_hash=data["secret_hash"],
            timeout=data["timeout"],
            status=data["status"],
            created_at=data["created_at"],
            accepted_at=data.get("accepted_at"),
            completed_at=data.get("completed_at"),
            secret=data.get("secret"),
            initiator_tx_hash=data.get("initiator_tx_hash"),
            counterparty_tx_hash=data.get("counterparty_tx_hash"),
        )


@dataclass
class SwapExecution:
    """Atomic swap execution state."""

    proposal_id: str
    execution_phase: str = "initiated"  # initiated, locked, revealed, completed
    initiator_locked: bool = False
    counterparty_locked: bool = False
    secret_revealed: bool = False
    execution_started: float = field(default_factory=time.time)
    lock_timeout: int = 3600  # 1 hour
    reveal_timeout: int = 1800  # 30 minutes

    def is_lock_expired(self) -> bool:
        """Check if lock phase is expired."""
        return time.time() - self.execution_started > self.lock_timeout

    def is_reveal_expired(self) -> bool:
        """Check if reveal phase is expired."""
        return time.time() - self.execution_started > self.reveal_timeout

    def can_proceed_to_reveal(self) -> bool:
        """Check if can proceed to reveal phase."""
        return self.initiator_locked and self.counterparty_locked

    def can_complete(self) -> bool:
        """Check if swap can be completed."""
        return (
            self.secret_revealed and self.initiator_locked and self.counterparty_locked
        )


@dataclass
class SwapValidator:
    """Validates atomic swap operations."""

    validation_rules: Dict[str, Any] = field(default_factory=dict)
    validation_cache: Dict[str, bool] = field(default_factory=dict)

    def validate_proposal(self, proposal: SwapProposal) -> bool:
        """Validate swap proposal."""
        # Check basic requirements
        if any(
            type(value) is not int or not 0 < value < 2**256
            for value in (proposal.source_amount, proposal.target_amount)
        ):
            return False

        if proposal.source_chain == proposal.target_chain:
            return False

        if proposal.initiator == proposal.counterparty:
            return False

        # Check timeout
        if type(proposal.timeout) is not int or proposal.timeout <= 0:
            return False

        # Check secret hash format
        if not isinstance(proposal.secret_hash, str) or len(proposal.secret_hash) != 64:
            return False
        try:
            if len(bytes.fromhex(proposal.secret_hash)) != 32:
                return False
        except ValueError:
            return False
        return True

    def validate_secret(self, secret: str, secret_hash: str) -> bool:
        """Validate secret against hash."""
        if not secret or not secret_hash:
            return False

        # Calculate hash of secret
        calculated_hash = hashlib.sha256(secret.encode()).hexdigest()
        return calculated_hash == secret_hash

    def validate_execution(
        self, execution: SwapExecution, proposal: SwapProposal
    ) -> bool:
        """Validate swap execution."""
        # Check if execution is not expired
        if execution.is_lock_expired():
            return False

        # Check if both parties have locked funds
        if not execution.initiator_locked or not execution.counterparty_locked:
            return False

        return True


@dataclass(frozen=True)
class LockReceipt:
    """Result of a trusted backend verifying an on-chain HTLC, not wire claims."""

    proposal_hash: str
    party: str
    tx_hash: str
    chain: str
    asset: str
    amount: int
    recipient: str
    secret_hash: str
    refund_timestamp: int
    confirmations: int


@dataclass(frozen=True)
class SettlementReceipt:
    proposal_hash: str
    initiator_redemption: str
    counterparty_redemption: str
    secret_hash: str


def _valid_tx_hash(value):
    if not isinstance(value, str):
        return False
    value = value.removeprefix("0x")
    try:
        return len(value) == 64 and len(bytes.fromhex(value)) == 32
    except ValueError:
        return False


def _serialized(method):
    @wraps(method)
    def invoke(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return invoke


class AtomicSwap:
    """Atomic swap implementation."""

    def __init__(self, verification_backend=None, min_confirmations=6):
        """Backend must independently verify HTLC terms and chain finality."""
        if type(min_confirmations) is not int or min_confirmations < 1:
            raise ValueError("Positive confirmation threshold required")
        self.verification_backend = verification_backend
        self.min_confirmations = min_confirmations
        self._lock = threading.RLock()
        self._receipts = {}
        self.proposals: Dict[str, SwapProposal] = {}
        self.executions: Dict[str, SwapExecution] = {}
        self.validator = SwapValidator()
        self.swap_metrics = {
            "proposals_created": 0,
            "proposals_accepted": 0,
            "swaps_completed": 0,
            "swaps_failed": 0,
        }

    @_serialized
    def create_proposal(
        self,
        initiator: str,
        counterparty: str,
        source_chain: str,
        target_chain: str,
        source_asset: str,
        target_asset: str,
        source_amount: int,
        target_amount: int,
        timeout: int = 3600,
    ) -> Optional[SwapProposal]:
        """Create atomic swap proposal."""
        # Generate secret and hash
        secret = secrets.token_hex(32)
        secret_hash = hashlib.sha256(secret.encode()).hexdigest()

        # Create proposal
        proposal_id = self._generate_proposal_id()
        proposal = SwapProposal(
            proposal_id=proposal_id,
            initiator=initiator,
            counterparty=counterparty,
            source_chain=source_chain,
            target_chain=target_chain,
            source_asset=source_asset,
            target_asset=target_asset,
            source_amount=source_amount,
            target_amount=target_amount,
            secret_hash=secret_hash,
            timeout=timeout,
            secret=secret,  # Store secret for initiator
        )

        # Validate proposal
        if not self.validator.validate_proposal(proposal):
            return None

        self.proposals[proposal_id] = proposal
        self.swap_metrics["proposals_created"] += 1

        return proposal

    @_serialized
    def accept_proposal(
        self, proposal_id: str, counterparty: str
    ) -> Optional[SwapExecution]:
        """Accept atomic swap proposal."""
        if proposal_id not in self.proposals:
            return None

        proposal = self.proposals[proposal_id]

        # Check if proposal is still valid
        if proposal.status != "pending" or proposal.is_expired():
            return None

        # Check counterparty
        if proposal.counterparty != counterparty:
            return None

        # Update proposal status
        proposal.status = "accepted"
        proposal.accepted_at = time.time()

        # Create execution
        execution = SwapExecution(proposal_id=proposal_id)
        self.executions[proposal_id] = execution

        self.swap_metrics["proposals_accepted"] += 1

        return execution

    @_serialized
    def lock_funds(self, proposal_id: str, party: str, tx_hash: str) -> bool:
        """Lock funds for atomic swap."""
        if proposal_id not in self.proposals or proposal_id not in self.executions:
            return False

        proposal = self.proposals[proposal_id]
        execution = self.executions[proposal_id]

        # Check if proposal is accepted
        if proposal.status != "accepted":
            return False

        # Check if execution is not expired
        if execution.is_lock_expired():
            proposal.status = "expired"
            return False

        if (
            self.verification_backend is None
            or proposal.is_expired()
            or not _valid_tx_hash(tx_hash)
        ):
            return False
        if party not in {proposal.initiator, proposal.counterparty}:
            return False
        if party in self._receipts.get(proposal_id, {}):
            return False
        try:
            receipt = self.verification_backend.verify_lock(
                deepcopy(proposal), party, tx_hash
            )
            initiator = party == proposal.initiator
            chain = proposal.source_chain if initiator else proposal.target_chain
            asset = proposal.source_asset if initiator else proposal.target_asset
            amount = proposal.source_amount if initiator else proposal.target_amount
            recipient = proposal.counterparty if initiator else proposal.initiator
            if (
                not isinstance(receipt, LockReceipt)
                or receipt.proposal_hash != proposal.calculate_hash()
                or receipt.party != party
                or receipt.tx_hash != tx_hash
                or receipt.chain != chain
                or receipt.asset != asset
                or receipt.amount != amount
                or type(receipt.amount) is not int
                or receipt.recipient != recipient
                or receipt.secret_hash != proposal.secret_hash
                or type(receipt.confirmations) is not int
                or receipt.confirmations < self.min_confirmations
                or type(receipt.refund_timestamp) is not int
                or not time.time() + 60
                < receipt.refund_timestamp
                <= proposal.created_at + proposal.timeout
            ):
                return False
            other = self._receipts.get(proposal_id, {})
            source = receipt if initiator else other.get(proposal.initiator)
            target = other.get(proposal.counterparty) if initiator else receipt
            if (
                source
                and target
                and source.refund_timestamp - target.refund_timestamp < 60
            ):
                return False
        except Exception:
            return False
        self._receipts.setdefault(proposal_id, {})[party] = receipt

        # Update execution based on party
        if party == proposal.initiator:
            execution.initiator_locked = True
            proposal.initiator_tx_hash = tx_hash
        elif party == proposal.counterparty:
            execution.counterparty_locked = True
            proposal.counterparty_tx_hash = tx_hash
        else:
            return False

        # Check if both parties have locked funds
        if execution.can_proceed_to_reveal():
            execution.execution_phase = "locked"

        return True

    @_serialized
    def reveal_secret(self, proposal_id: str, secret: str) -> bool:
        """Reveal secret for atomic swap."""
        if proposal_id not in self.proposals or proposal_id not in self.executions:
            return False

        proposal = self.proposals[proposal_id]
        execution = self.executions[proposal_id]

        # Check if execution is in locked phase
        if execution.execution_phase != "locked":
            return False

        receipts = self._receipts.get(proposal_id, {})
        if (
            len(receipts) != 2
            or proposal.is_expired()
            or any(time.time() >= r.refund_timestamp for r in receipts.values())
        ):
            return False

        if any(r.proposal_hash != proposal.calculate_hash() for r in receipts.values()):
            return False
        try:
            for party, receipt in receipts.items():
                current = self.verification_backend.verify_lock(
                    deepcopy(proposal), party, receipt.tx_hash
                )
                if (
                    not isinstance(current, LockReceipt)
                    or type(current.confirmations) is not int
                    or current.confirmations < self.min_confirmations
                    or replace(current, confirmations=receipt.confirmations) != receipt
                ):
                    return False
        except Exception:
            return False

        # Check if reveal is not expired
        if execution.is_reveal_expired():
            proposal.status = "expired"
            return False

        # Validate secret
        if not self.validator.validate_secret(secret, proposal.secret_hash):
            return False

        # Update execution
        execution.secret_revealed = True
        execution.execution_phase = "revealed"

        return True

    @_serialized
    def complete_swap(self, proposal_id: str) -> bool:
        """Complete atomic swap."""
        if proposal_id not in self.proposals or proposal_id not in self.executions:
            return False

        proposal = self.proposals[proposal_id]
        execution = self.executions[proposal_id]

        # Check if swap can be completed
        if not execution.can_complete():
            return False

        receipts = self._receipts.get(proposal_id, {})
        if (
            self.verification_backend is None
            or len(receipts) != 2
            or any(
                r.proposal_hash != proposal.calculate_hash() for r in receipts.values()
            )
        ):
            return False
        try:
            settlement = self.verification_backend.verify_settlement(
                deepcopy(proposal), dict(receipts)
            )
            if (
                not isinstance(settlement, SettlementReceipt)
                or settlement.proposal_hash != proposal.calculate_hash()
                or settlement.secret_hash != proposal.secret_hash
            ):
                return False
            for transaction_id in (
                settlement.initiator_redemption,
                settlement.counterparty_redemption,
            ):
                if not _valid_tx_hash(transaction_id):
                    return False
        except Exception:
            return False

        # Update proposal status
        proposal.status = "completed"
        proposal.completed_at = time.time()

        # Update execution
        execution.execution_phase = "completed"

        self.swap_metrics["swaps_completed"] += 1

        return True

    @_serialized
    def cancel_proposal(self, proposal_id: str, party: str) -> bool:
        """Cancel atomic swap proposal."""
        if proposal_id not in self.proposals:
            return False

        proposal = self.proposals[proposal_id]
        if self._receipts.get(proposal_id):
            return False

        # Check if proposal can be cancelled
        if proposal.status not in ["pending", "accepted"]:
            return False

        # Check if party is authorized to cancel
        if party not in [proposal.initiator, proposal.counterparty]:
            return False

        # Update proposal status
        proposal.status = "cancelled"

        return True

    def get_proposal(self, proposal_id: str) -> Optional[SwapProposal]:
        """Get swap proposal by ID."""
        return self.proposals.get(proposal_id)

    def get_execution(self, proposal_id: str) -> Optional[SwapExecution]:
        """Get swap execution by proposal ID."""
        return self.executions.get(proposal_id)

    def get_proposals_by_party(self, party: str) -> List[SwapProposal]:
        """Get proposals by party."""
        return [
            p
            for p in self.proposals.values()
            if p.initiator == party or p.counterparty == party
        ]

    def get_proposals_by_status(self, status: str) -> List[SwapProposal]:
        """Get proposals by status."""
        return [p for p in self.proposals.values() if p.status == status]

    def cleanup_expired_proposals(self) -> int:
        """Clean up expired proposals."""
        expired_count = 0
        current_time = time.time()

        # Collect expired proposal IDs to remove
        expired_proposal_ids = []

        for proposal_id, proposal in self.proposals.items():
            if proposal.is_expired() and proposal.status in ["pending", "accepted"]:
                proposal.status = "expired"
                expired_proposal_ids.append(proposal_id)
                expired_count += 1
                self.swap_metrics["swaps_failed"] += 1

        # Remove expired proposals
        for proposal_id in expired_proposal_ids:
            del self.proposals[proposal_id]
            # Also remove associated execution if exists
            if proposal_id in self.executions:
                del self.executions[proposal_id]

        return expired_count

    def get_swap_metrics(self) -> Dict[str, Any]:
        """Get atomic swap metrics."""
        return {
            "total_proposals": len(self.proposals),
            "active_proposals": len(self.get_proposals_by_status("pending"))
            + len(self.get_proposals_by_status("accepted")),
            "completed_swaps": len(self.get_proposals_by_status("completed")),
            "failed_swaps": len(self.get_proposals_by_status("expired"))
            + len(self.get_proposals_by_status("cancelled")),
            "metrics": self.swap_metrics,
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get atomic swap statistics (alias for get_swap_metrics)."""
        return self.get_swap_metrics()

    def _generate_proposal_id(self) -> str:
        """Generate unique proposal ID."""
        timestamp = str(int(time.time() * 1000))
        random_data = secrets.token_hex(4)
        return f"swap_{timestamp}_{random_data}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "proposals": {k: v.to_dict() for k, v in self.proposals.items()},
            "executions": {
                k: {
                    "proposal_id": v.proposal_id,
                    "execution_phase": v.execution_phase,
                    "initiator_locked": v.initiator_locked,
                    "counterparty_locked": v.counterparty_locked,
                    "secret_revealed": v.secret_revealed,
                    "execution_started": v.execution_started,
                    "lock_timeout": v.lock_timeout,
                    "reveal_timeout": v.reveal_timeout,
                }
                for k, v in self.executions.items()
            },
            "swap_metrics": self.swap_metrics,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AtomicSwap":
        """Create from dictionary."""
        if data.get("executions") or any(
            value.get("status") != "pending"
            for value in data.get("proposals", {}).values()
        ):
            raise ValueError(
                "Advanced swap state requires backend receipt re-verification"
            )
        atomic_swap = cls()

        # Restore proposals
        atomic_swap.proposals = {
            k: SwapProposal.from_dict(v) for k, v in data["proposals"].items()
        }

        # Restore executions
        atomic_swap.executions = {
            k: SwapExecution(
                proposal_id=v["proposal_id"],
                execution_phase=v["execution_phase"],
                initiator_locked=v["initiator_locked"],
                counterparty_locked=v["counterparty_locked"],
                secret_revealed=v["secret_revealed"],
                execution_started=v["execution_started"],
                lock_timeout=v["lock_timeout"],
                reveal_timeout=v["reveal_timeout"],
            )
            for k, v in data["executions"].items()
        }

        # Restore metrics
        atomic_swap.swap_metrics = data["swap_metrics"]

        return atomic_swap


class AtomicSwapManager:
    """Manager for atomic swap operations."""

    def __init__(self):
        """Initialize atomic swap manager."""
        self.swaps: Dict[str, AtomicSwap] = {}
        self.proposals: Dict[str, SwapProposal] = {}

    def execute_swap(self, proposal):
        return {
            "success": False,
            "reason": "verified_settlement_backend_required",
            "initiator_tx_id": None,
            "counterparty_tx_id": None,
        }

    def handle_timeout(self, proposal):
        return {
            "timed_out": proposal.is_expired(),
            "refund_tx_id": None,
            "reason": "chain_verified_refund_backend_required",
        }

    def create_swap(self, swap_id: str) -> AtomicSwap:
        """Create a new atomic swap."""
        if not isinstance(swap_id, str) or not swap_id or swap_id in self.swaps:
            raise ValueError("Swap ID must be nonempty and unique")
        swap = AtomicSwap()
        self.swaps[swap_id] = swap
        return swap

    def get_swap(self, swap_id: str) -> Optional[AtomicSwap]:
        """Get an atomic swap by ID."""
        return self.swaps.get(swap_id)

    def create_proposal(
        self,
        proposal_id: str,
        initiator: str,
        counterparty: str,
        source_chain: str,
        target_chain: str,
        source_asset: str,
        target_asset: str,
        source_amount: int,
        target_amount: int,
        timeout: int = 3600,
    ) -> SwapProposal:
        """Create a new swap proposal."""
        secret = secrets.token_hex(32)
        secret_hash = hashlib.sha256(secret.encode()).hexdigest()

        proposal = SwapProposal(
            proposal_id=proposal_id,
            initiator=initiator,
            counterparty=counterparty,
            source_chain=source_chain,
            target_chain=target_chain,
            source_asset=source_asset,
            target_asset=target_asset,
            source_amount=source_amount,
            target_amount=target_amount,
            secret_hash=secret_hash,
            timeout=timeout,
            secret=secret,
        )

        self.proposals[proposal_id] = proposal
        return proposal

    def get_proposal(self, proposal_id: str) -> Optional[SwapProposal]:
        """Get a proposal by ID."""
        return self.proposals.get(proposal_id)

    def accept_proposal(self, proposal_id: str) -> bool:
        """Accept a swap proposal."""
        proposal = self.proposals.get(proposal_id)
        if not proposal or proposal.status != SwapStatus.PENDING.value:
            return False

        proposal.status = SwapStatus.ACCEPTED.value
        proposal.accepted_at = time.time()
        return True

    def complete_proposal(self, proposal_id: str) -> bool:
        """Complete a swap proposal."""
        proposal = self.proposals.get(proposal_id)
        if not proposal or proposal.status != SwapStatus.ACCEPTED.value:
            return False

        swap = self.swaps.get(proposal_id)
        return swap.complete_swap(proposal_id) if swap is not None else False

    def cancel_proposal(self, proposal_id: str) -> bool:
        """Cancel a swap proposal."""
        proposal = self.proposals.get(proposal_id)
        if not proposal or proposal.status not in [
            SwapStatus.PENDING.value,
            SwapStatus.ACCEPTED.value,
        ]:
            return False

        proposal.status = SwapStatus.CANCELLED.value
        return True

    def get_all_proposals(self) -> List[SwapProposal]:
        """Get all proposals."""
        return list(self.proposals.values())

    def get_proposals_by_status(self, status: SwapStatus) -> List[SwapProposal]:
        """Get proposals by status."""
        return [p for p in self.proposals.values() if p.status == status.value]
