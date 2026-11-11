"""
Bridge Validator Network with BFT Consensus

This module provides a Byzantine Fault Tolerant validator network for bridge operations including:
- Validator registration and management
- BFT consensus for bridge decisions
- Slashing mechanisms for malicious validators
- Emergency pause functionality
- Governance integration
"""

import asyncio
import hashlib
import json
import time
from typing import Dict, List, Optional, Tuple, Any, Union, Set
from dataclasses import dataclass, field
from decimal import Decimal
import secrets
from enum import Enum
import threading
import math
from copy import deepcopy
from dataclasses import asdict

from ...crypto.signatures import PublicKey, Signature

from ...errors import BridgeError, ClientError
from ...logging import get_logger
from ..universal import UniversalBridge, BridgeConfig, ChainType, UniversalTransaction

logger = get_logger(__name__)


class ValidatorStatus(Enum):
    """Validator status."""

    ACTIVE = "active"
    INACTIVE = "inactive"
    SLASHED = "slashed"
    PENDING = "pending"


class ConsensusPhase(Enum):
    """Consensus phases."""

    PREPARE = "prepare"
    PRE_COMMIT = "pre_commit"
    COMMIT = "commit"
    DECIDE = "decide"


@dataclass
class Validator:
    """Validator information."""

    address: str
    public_key: str
    stake: int
    status: ValidatorStatus
    commission_rate: float = 0.0  # 0.0 to 1.0
    last_heartbeat: float = field(default_factory=time.time)
    slashing_count: int = 0
    total_rewards: int = 0
    created_at: float = field(default_factory=time.time)


@dataclass
class ConsensusMessage:
    """Consensus message."""

    message_id: str
    validator_address: str
    phase: ConsensusPhase
    proposal_id: str
    vote: bool
    signature: str
    timestamp: float = field(default_factory=time.time)


@dataclass
class BridgeProposal:
    """Bridge proposal for consensus."""

    proposal_id: str
    transaction: UniversalTransaction
    proposer: str
    created_at: float = field(default_factory=time.time)
    status: str = "pending"  # pending, approved, rejected, executed
    electorate: Dict[str, str] = field(default_factory=dict)
    required_votes: int = 0
    commitment: bytes = b""
    votes: Dict[str, bool] = field(default_factory=dict)
    consensus_reached: bool = False


@dataclass
class ValidatorConfig:
    """Configuration for validator network."""

    min_validators: int = 4
    max_validators: int = 100
    min_stake: int = 1000000000000000000000  # 1000 tokens
    max_stake: int = 100000000000000000000000  # 100000 tokens
    consensus_threshold: float = 0.67  # 2/3 majority
    heartbeat_interval: float = 30.0  # seconds
    heartbeat_timeout: float = 120.0  # seconds
    consensus_timeout: float = 300.0  # seconds
    slashing_threshold: int = 3  # strikes before slashing
    enable_emergency_pause: bool = True
    emergency_pause_threshold: float = 0.5  # 50% of validators

    network_id: str = "dubchain-bridge"
    max_proposals: int = 10000

    def __post_init__(self):
        if (
            type(self.min_validators) is not int
            or type(self.max_validators) is not int
            or not 1 <= self.min_validators <= self.max_validators
        ):
            raise ValueError("Invalid validator limits")
        if (
            type(self.min_stake) is not int
            or type(self.max_stake) is not int
            or not 0 <= self.min_stake <= self.max_stake
        ):
            raise ValueError("Invalid stake limits")
        if (
            isinstance(self.consensus_threshold, bool)
            or not math.isfinite(self.consensus_threshold)
            or not 2 / 3 < self.consensus_threshold <= 1
        ):
            raise ValueError("Consensus threshold must exceed two thirds")
        if (
            not isinstance(self.network_id, str)
            or not 1 <= len(self.network_id.encode()) <= 128
        ):
            raise ValueError("Invalid network identity")
        if type(self.max_proposals) is not int or self.max_proposals < 1:
            raise ValueError("Invalid proposal capacity")
        if (
            isinstance(self.consensus_timeout, bool)
            or not math.isfinite(self.consensus_timeout)
            or self.consensus_timeout <= 0
        ):
            raise ValueError("Invalid consensus timeout")


class ValidatorManager:
    """Manages validator registration and status."""

    def __init__(self, config: ValidatorConfig):
        self.config = config
        self.validators: Dict[str, Validator] = {}
        self.validator_lock = threading.Lock()

    def register_validator(self, address: str, public_key: str, stake: int) -> bool:
        """Register a new validator."""
        with self.validator_lock:
            if address in self.validators:
                return False

            if (
                type(stake) is not int
                or not self.config.min_stake <= stake <= self.config.max_stake
            ):
                return False
            if not isinstance(address, str) or not 0 < len(address.encode()) <= 256:
                return False
            try:
                public_key = PublicKey.from_hex(public_key).to_hex()
            except (ValueError, TypeError):
                return False
            if any(v.public_key == public_key for v in self.validators.values()):
                return False

            if len(self.validators) >= self.config.max_validators:
                return False

            validator = Validator(
                address=address,
                public_key=public_key,
                stake=stake,
                status=ValidatorStatus.PENDING,
            )

            self.validators[address] = validator
            logger.info(f"Validator {address} registered with stake {stake}")
            return True

    def activate_validator(self, address: str) -> bool:
        """Activate a validator."""
        with self.validator_lock:
            if address not in self.validators:
                return False

            validator = self.validators[address]
            if validator.status != ValidatorStatus.PENDING:
                return False

            validator.status = ValidatorStatus.ACTIVE
            logger.info(f"Validator {address} activated")
            return True

    def slash_validator(self, address: str, reason: str) -> bool:
        """Slash a validator for malicious behavior."""
        with self.validator_lock:
            if address not in self.validators:
                return False

            validator = self.validators[address]
            validator.slashing_count += 1

            if validator.slashing_count >= self.config.slashing_threshold:
                validator.status = ValidatorStatus.SLASHED
                logger.warning(f"Validator {address} slashed: {reason}")
                return True

            logger.warning(
                f"Validator {address} strike {validator.slashing_count}: {reason}"
            )
            return False

    def update_heartbeat(self, address: str) -> bool:
        """Update validator heartbeat."""
        with self.validator_lock:
            if address not in self.validators:
                return False

            validator = self.validators[address]
            validator.last_heartbeat = time.time()
            return True

    def get_active_validators(self) -> List[Validator]:
        """Get list of active validators."""
        with self.validator_lock:
            return [
                deepcopy(v)
                for v in self.validators.values()
                if v.status == ValidatorStatus.ACTIVE
            ]

    def is_validator_active(self, address: str) -> bool:
        """Check if validator is active."""
        with self.validator_lock:
            if address not in self.validators:
                return False

            validator = self.validators[address]
            return validator.status == ValidatorStatus.ACTIVE

    def get_validator_stake(self, address: str) -> int:
        """Get validator stake."""
        with self.validator_lock:
            if address not in self.validators:
                return 0

            return self.validators[address].stake


class BFTConsensus:
    """Verified local ballots; approval does not execute or settle a bridge transfer."""

    def __init__(self, validator_manager, config):
        self.validator_manager, self.config = validator_manager, config
        self.active_proposals, self.consensus_messages = {}, {}
        self.consensus_lock = threading.RLock()

    def propose_transaction(self, transaction, proposer):
        validators = self.validator_manager.get_active_validators()
        electorate = {v.address: v.public_key for v in validators}
        if proposer not in electorate or len(electorate) < self.config.min_validators:
            raise BridgeError(
                "An active proposer and minimum validator membership are required"
            )
        if not isinstance(transaction, UniversalTransaction):
            raise ValueError("A typed bridge transaction is required")
        transaction = deepcopy(transaction)
        proposal_id = "proposal_" + secrets.token_hex(16)
        required = max(
            math.ceil(len(electorate) * self.config.consensus_threshold),
            len(electorate) * 2 // 3 + 1,
        )
        document = {
            "network": self.config.network_id,
            "proposal": proposal_id,
            "transaction": asdict(transaction),
            "electorate": electorate,
            "required_votes": required,
        }
        payload = json.dumps(
            document,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=lambda value: (
                value.value
                if isinstance(value, Enum)
                else (_ for _ in ()).throw(TypeError("Unsupported proposal value"))
            ),
        ).encode()
        if len(payload) > 1024 * 1024:
            raise ValueError("Proposal exceeds size limit")
        commitment = hashlib.sha256(payload).digest()
        with self.consensus_lock:
            if len(self.active_proposals) >= self.config.max_proposals:
                raise BridgeError("Proposal capacity exhausted")
            self.active_proposals[proposal_id] = BridgeProposal(
                proposal_id,
                transaction,
                proposer,
                electorate=electorate,
                required_votes=required,
                commitment=commitment,
            )
            self.consensus_messages[proposal_id] = []
        return proposal_id

    def signing_message(self, proposal_id, validator_address, vote):
        if type(vote) is not bool:
            raise ValueError("Ballot must be boolean")
        with self.consensus_lock:
            proposal = self.active_proposals[proposal_id]
            if validator_address not in proposal.electorate:
                raise ValueError("Validator is outside the proposal electorate")
            identity = validator_address.encode()
            return (
                b"DUBCHAIN-BRIDGE-VOTE-1\0"
                + proposal.commitment
                + len(identity).to_bytes(2, "big")
                + identity
                + bytes([vote])
            )

    def vote_on_proposal(self, proposal_id, validator_address, vote, signature):
        with self.consensus_lock:
            proposal = self.active_proposals.get(proposal_id)
            if (
                proposal is None
                or proposal.status != "pending"
                or type(vote) is not bool
            ):
                return False
            if time.time() - proposal.created_at >= self.config.consensus_timeout:
                proposal.status = "expired"
                return False
            if (
                validator_address not in proposal.electorate
                or validator_address in proposal.votes
                or not self.validator_manager.is_validator_active(validator_address)
            ):
                return False
            try:
                message = self.signing_message(proposal_id, validator_address, vote)
                key = PublicKey.from_hex(proposal.electorate[validator_address])
                if not key.verify(Signature.from_hex(signature, message), message):
                    return False
            except (TypeError, ValueError, AttributeError):
                return False
            proposal.votes[validator_address] = vote
            self.consensus_messages[proposal_id].append(
                ConsensusMessage(
                    "msg_" + secrets.token_hex(8),
                    validator_address,
                    ConsensusPhase.PRE_COMMIT,
                    proposal_id,
                    vote,
                    signature,
                )
            )
            self._check_consensus(proposal_id)
            return True

    def _check_consensus(self, proposal_id):
        proposal = self.active_proposals[proposal_id]
        yes = sum(vote is True for vote in proposal.votes.values())
        no = sum(vote is False for vote in proposal.votes.values())
        if yes >= proposal.required_votes or no >= proposal.required_votes:
            proposal.consensus_reached = True
            proposal.status = (
                "approved" if yes >= proposal.required_votes else "rejected"
            )

    def get_proposal_status(self, proposal_id):
        with self.consensus_lock:
            proposal = self.active_proposals.get(proposal_id)
            if proposal is None:
                return None
            return {
                "proposal_id": proposal_id,
                "status": proposal.status,
                "consensus_reached": proposal.consensus_reached,
                "votes": dict(proposal.votes),
                "total_votes": len(proposal.votes),
                "required_votes": proposal.required_votes,
                "created_at": proposal.created_at,
            }

    def get_pending_proposals(self):
        with self.consensus_lock:
            for proposal in self.active_proposals.values():
                if (
                    proposal.status == "pending"
                    and time.time() - proposal.created_at
                    >= self.config.consensus_timeout
                ):
                    proposal.status = "expired"
            return [
                deepcopy(p)
                for p in self.active_proposals.values()
                if p.status == "pending"
            ]


class EmergencyManager:
    """Signed, epoch-bound administrative ballots using the same verified quorum."""

    def __init__(self, validator_manager, config):
        self.validator_manager, self.config = validator_manager, config
        self.emergency_paused = False
        self.emergency_votes = {}
        self.emergency_lock = threading.RLock()
        self._ballots = BFTConsensus(validator_manager, config)
        self._actions = {}
        self._epoch = 0

    def signing_message(self, validator_address, action, reason=""):
        from ..universal import UniversalAddress, TokenType

        if (
            action not in {"pause", "resume"}
            or not isinstance(reason, str)
            or len(reason.encode()) > 1024
        ):
            raise ValueError("Invalid control action")
        if (
            not self.config.enable_emergency_pause
            or not self.validator_manager.is_validator_active(validator_address)
        ):
            raise ValueError("Control action is unavailable")
        with self.emergency_lock:
            if (action == "pause") == self.emergency_paused:
                raise ValueError("Control action does not match current state")
            identity = (self._epoch, action, reason)
            proposal_id = self._actions.get(identity)
            if proposal_id is None:
                transaction = UniversalTransaction(
                    "control_" + secrets.token_hex(16),
                    UniversalAddress(ChainType.ETHEREUM, "local-control"),
                    UniversalAddress(ChainType.ETHEREUM, "local-control"),
                    1,
                    TokenType.NATIVE,
                    data=json.dumps(
                        {"epoch": self._epoch, "action": action, "reason": reason},
                        sort_keys=True,
                    ),
                )
                proposal_id = self._ballots.propose_transaction(
                    transaction, validator_address
                )
                self._actions[identity] = proposal_id
            return self._ballots.signing_message(proposal_id, validator_address, True)

    def _vote(self, address, action, reason, signature):
        with self.emergency_lock:
            try:
                identity = (self._epoch, action, reason)
                proposal_id = self._actions.get(identity)
                if proposal_id is None:
                    return False
                if not self._ballots.vote_on_proposal(
                    proposal_id, address, True, signature
                ):
                    return False
                if (
                    self._ballots.get_proposal_status(proposal_id)["status"]
                    == "approved"
                ):
                    self.emergency_paused = action == "pause"
                    self._epoch += 1
                    self._actions.clear()
                    self._ballots = BFTConsensus(self.validator_manager, self.config)
                return True
            except (ValueError, KeyError, BridgeError):
                return False

    def request_emergency_pause(self, validator_address, reason, signature=None):
        return self._vote(validator_address, "pause", reason, signature)

    def request_emergency_resume(self, validator_address, signature=None):
        return self._vote(validator_address, "resume", "", signature)

    def is_emergency_paused(self):
        with self.emergency_lock:
            return self.emergency_paused


class BridgeValidatorNetwork:
    """Main bridge validator network implementation."""

    def __init__(self, universal_bridge=None, config=None):
        if isinstance(universal_bridge, ValidatorConfig):
            if config is not None:
                raise ValueError("Validator configuration supplied twice")
            config, universal_bridge = universal_bridge, None
        config = config or ValidatorConfig()
        self.universal_bridge = universal_bridge
        self.config = config
        self.validator_manager = ValidatorManager(config)
        self.consensus = BFTConsensus(self.validator_manager, config)
        self.emergency_manager = EmergencyManager(self.validator_manager, config)

        self._running = False
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._consensus_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        """Start the validator network."""
        if self._running:
            return

        self._running = True

        # Start heartbeat monitoring
        self._heartbeat_task = asyncio.create_task(self._heartbeat_monitor())

        # Start consensus processing
        self._consensus_task = asyncio.create_task(self._consensus_processor())

        logger.info("Bridge validator network started")

    async def stop(self) -> None:
        """Stop the validator network."""
        self._running = False

        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

        if self._consensus_task:
            self._consensus_task.cancel()
            try:
                await self._consensus_task
            except asyncio.CancelledError:
                pass

        logger.info("Bridge validator network stopped")

    async def _heartbeat_monitor(self) -> None:
        """Monitor validator heartbeats."""
        while self._running:
            try:
                current_time = time.time()
                active_validators = self.validator_manager.get_active_validators()

                for validator in active_validators:
                    if (
                        current_time - validator.last_heartbeat
                        > self.config.heartbeat_timeout
                    ):
                        logger.warning(
                            f"Validator {validator.address} heartbeat timeout"
                        )
                        # Could implement slashing here

                await asyncio.sleep(self.config.heartbeat_interval)

            except Exception as e:
                logger.error(f"Error in heartbeat monitor: {e}")
                await asyncio.sleep(self.config.heartbeat_interval)

    async def _consensus_processor(self) -> None:
        """Process consensus proposals."""
        while self._running:
            try:
                # Check for emergency pause
                if self.emergency_manager.is_emergency_paused():
                    await asyncio.sleep(10)
                    continue

                # Process approved proposals
                pending_proposals = self.consensus.get_pending_proposals()

                for proposal in pending_proposals:
                    # Check timeout
                    if (
                        time.time() - proposal.created_at
                        > self.config.consensus_timeout
                    ):
                        proposal.status = "rejected"
                        logger.warning(f"Proposal {proposal.proposal_id} timed out")

                await asyncio.sleep(5)

            except Exception as e:
                logger.error(f"Error in consensus processor: {e}")
                await asyncio.sleep(5)

    def register_validator(self, address: str, public_key: str, stake: int) -> bool:
        """Register a new validator."""
        return self.validator_manager.register_validator(address, public_key, stake)

    def activate_validator(self, address: str) -> bool:
        """Activate a validator."""
        return self.validator_manager.activate_validator(address)

    def propose_transaction(
        self, transaction: UniversalTransaction, proposer: str
    ) -> str:
        """Propose a transaction for consensus."""
        if self.emergency_manager.is_emergency_paused():
            raise BridgeError("Bridge is in emergency pause")

        return self.consensus.propose_transaction(transaction, proposer)

    def vote_on_proposal(
        self, proposal_id: str, validator_address: str, vote: bool, signature: str
    ) -> bool:
        """Vote on a proposal."""
        if self.emergency_manager.is_emergency_paused():
            return False

        return self.consensus.vote_on_proposal(
            proposal_id, validator_address, vote, signature
        )

    def request_emergency_pause(
        self, validator_address: str, reason: str, signature=None
    ) -> bool:
        """Request emergency pause."""
        return self.emergency_manager.request_emergency_pause(
            validator_address, reason, signature
        )

    def request_emergency_resume(self, validator_address: str, signature=None) -> bool:
        """Request emergency resume."""
        return self.emergency_manager.request_emergency_resume(
            validator_address, signature
        )

    def get_network_stats(self) -> Dict[str, Any]:
        """Get network statistics."""
        active_validators = self.validator_manager.get_active_validators()
        total_stake = sum(v.stake for v in active_validators)

        return {
            "total_validators": len(self.validator_manager.validators),
            "active_validators": len(active_validators),
            "total_stake": total_stake,
            "min_stake": self.config.min_stake,
            "max_stake": self.config.max_stake,
            "consensus_threshold": self.config.consensus_threshold,
            "emergency_paused": self.emergency_manager.is_emergency_paused(),
            "pending_proposals": len(self.consensus.get_pending_proposals()),
            "running": self._running,
        }

    def get_validator_info(self, address: str) -> Optional[Dict[str, Any]]:
        """Get validator information."""
        if address not in self.validator_manager.validators:
            return None

        validator = self.validator_manager.validators[address]
        return {
            "address": validator.address,
            "stake": validator.stake,
            "status": validator.status.value,
            "commission_rate": validator.commission_rate,
            "slashing_count": validator.slashing_count,
            "total_rewards": validator.total_rewards,
            "last_heartbeat": validator.last_heartbeat,
            "created_at": validator.created_at,
        }
