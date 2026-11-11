"""Validated local state-channel updates; no on-chain settlement is implied."""

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import threading
import time

from .channel_protocol import (
    ChannelId,
    ChannelConfig,
    ChannelStatus,
    ChannelEvent,
    ChannelCloseReason,
    StateUpdateType,
    InvalidStateUpdateError,
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def amount(value):
    return type(value) is int and value >= 0


@dataclass
class StateUpdate:
    update_id: str
    channel_id: ChannelId
    sequence_number: int
    update_type: StateUpdateType
    participants: list
    state_data: dict
    timestamp: int
    signatures: dict = field(default_factory=dict)
    nonce: int = 0

    def get_hash(self):
        return hashlib.sha256(
            b"DUBCHANNEL-UPDATE-1\0"
            + canonical(
                {
                    "update_id": self.update_id,
                    "channel_id": str(self.channel_id),
                    "sequence_number": self.sequence_number,
                    "update_type": self.update_type.value,
                    "participants": self.participants,
                    "state_data": self.state_data,
                    "timestamp": self.timestamp,
                    "nonce": self.nonce,
                }
            )
        ).digest()

    def add_signature(self, participant, signature):
        if participant not in self.participants:
            raise ValueError("Unknown update signer")
        self.signatures[participant] = signature

    def verify_signatures(self, public_keys):
        try:
            return bool(self.signatures) and all(
                participant in self.participants
                and participant in public_keys
                and public_keys[participant].verify(signature, self.get_hash())
                for participant, signature in self.signatures.items()
            )
        except (ValueError, TypeError, AttributeError):
            return False

    def has_required_signatures(self, config):
        participants = set(self.participants)
        required = (
            len(participants)
            if config.require_all_signatures
            else len(participants) // 2 + 1
        )
        return (
            len(participants) == len(self.participants)
            and set(self.signatures) <= participants
            and len(self.signatures) >= required
        )

    def to_dict(self):
        return {
            "update_id": self.update_id,
            "channel_id": str(self.channel_id),
            "sequence_number": self.sequence_number,
            "update_type": self.update_type.value,
            "participants": list(self.participants),
            "state_data": deepcopy(self.state_data),
            "timestamp": self.timestamp,
            "nonce": self.nonce,
            "signatures": {
                key: signature.to_hex() for key, signature in self.signatures.items()
            },
        }


@dataclass
class ChannelState:
    channel_id: ChannelId
    participants: list
    deposits: dict
    balances: dict
    sequence_number: int = 0
    last_update_timestamp: int = field(default_factory=lambda: int(time.time()))
    status: ChannelStatus = ChannelStatus.PENDING
    config: ChannelConfig = field(default_factory=ChannelConfig)
    opened_at: int | None = None
    closed_at: int | None = None
    close_reason: ChannelCloseReason | None = None

    def validate_balances(self):
        keys = set(self.participants)
        return (
            len(keys) >= 2
            and len(keys) == len(self.participants)
            and keys == set(self.deposits) == set(self.balances)
            and all(amount(value) for value in self.deposits.values())
            and all(amount(value) for value in self.balances.values())
            and sum(self.balances.values()) == sum(self.deposits.values())
        )

    def get_total_deposits(self):
        return sum(self.deposits.values())

    def can_update_state(self, update):
        return self.status == ChannelStatus.OPEN and self._matches(update)

    def _matches(self, update):
        return (
            str(update.channel_id) == str(self.channel_id)
            and type(update.sequence_number) is int
            and update.sequence_number == self.sequence_number + 1
            and len(update.participants) == len(set(update.participants))
            and set(update.participants) == set(self.participants)
        )

    def project(self, update, execute=False):
        if not self.validate_balances() or not self._matches(update):
            raise ValueError(
                "Invalid channel identity, participants, sequence or balance conservation"
            )
        if update.update_type == StateUpdateType.MULTI_PARTY:
            transfers = update.state_data.get("transfers")
            if not isinstance(transfers, list) or not transfers:
                raise ValueError("Transfers are required")
        elif update.update_type in (
            StateUpdateType.TRANSFER,
            StateUpdateType.CONDITIONAL,
        ):
            transfers = [update.state_data]
        else:
            raise ValueError("Unsupported state update type")
        if update.update_type == StateUpdateType.CONDITIONAL:
            condition = update.state_data.get("condition", {})
            if condition.get("type") != "time_based" or not amount(
                condition.get("target_time")
            ):
                raise ValueError("Unsupported condition")
            if execute and time.time() < condition["target_time"]:
                raise ValueError("Conditional transfer is not executable yet")
        balances = dict(self.balances)
        for transfer in transfers:
            sender, recipient, quantity = (
                transfer.get("sender"),
                transfer.get("recipient"),
                transfer.get("amount"),
            )
            if (
                sender not in balances
                or recipient not in balances
                or sender == recipient
                or not amount(quantity)
                or quantity == 0
            ):
                raise ValueError("Invalid transfer participant or amount")
            if balances[sender] < quantity:
                raise ValueError("Insufficient balance")
            balances[sender] -= quantity
            balances[recipient] += quantity
        if sum(balances.values()) != self.get_total_deposits():
            raise ValueError("Balance conservation violated")
        return balances

    def apply_state_update(self, update):
        if not self.can_update_state(update):
            raise ValueError("Channel is not open for this update")
        balances = self.project(update, execute=True)
        self.balances = balances
        self.sequence_number = update.sequence_number
        self.last_update_timestamp = update.timestamp
        return True

    def to_dict(self):
        return {
            "channel_id": str(self.channel_id),
            "participants": list(self.participants),
            "deposits": dict(self.deposits),
            "balances": dict(self.balances),
            "sequence_number": self.sequence_number,
            "last_update_timestamp": self.last_update_timestamp,
            "status": self.status.value,
            "config": self.config.to_dict(),
        }

    @classmethod
    def from_dict(cls, data):
        values = deepcopy(data)
        values["channel_id"] = ChannelId(values["channel_id"])
        values["status"] = ChannelStatus(values["status"])
        values["config"] = ChannelConfig.from_dict(values["config"])
        state = cls(**values)
        if (
            not state.validate_balances()
            or type(state.sequence_number) is not int
            or state.sequence_number < 0
        ):
            raise ValueError("Invalid imported state")
        return state


class StateValidator:
    def __init__(self, config):
        self.config, self.rules = config, {}

    def add_validation_rule(self, name, rule):
        self.rules[name] = rule

    def validate_state_update(self, update, state, public_keys):
        errors = []
        if type(update.nonce) is not int or update.nonce < 0:
            errors.append("Invalid update nonce")
        if type(update.timestamp) is not int or update.timestamp < 0:
            errors.append("Invalid update timestamp")
        if update.sequence_number != state.sequence_number + 1:
            errors.append("Invalid sequence number")
        if len(update.participants) != len(state.participants) or set(
            update.participants
        ) != set(state.participants):
            errors.append("Participant set mismatch")
        if str(update.channel_id) != str(state.channel_id):
            errors.append("Channel ID mismatch")
        if not update.verify_signatures(public_keys):
            errors.append("Invalid signatures")
        if not update.has_required_signatures(self.config):
            errors.append("Insufficient signatures")
        try:
            state.project(update)
            transfers = update.state_data.get("transfers", [update.state_data])
            if any(
                transfer.get("sender") not in update.signatures
                for transfer in transfers
            ):
                errors.append("Debiting participants must sign the update")
        except (ValueError, TypeError, AttributeError) as error:
            errors.append(str(error))
        for rule in self.rules.values():
            valid, reasons = rule(update, state, public_keys)
            if not valid:
                errors.extend(reasons)
        return not errors, errors


class StateChannel:
    def __init__(self, channel_id, config):
        self.channel_id, self.config = channel_id, deepcopy(config)
        self.state = None
        self.public_keys = {}
        self.handlers = {}
        self._lock = threading.RLock()

    def _event(self, event):
        for handler in self.handlers.get(event, ()):
            handler(event, deepcopy(self.state))

    def add_event_handler(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)

    def create_channel(self, participants, deposits, public_keys):
        with self._lock:
            if (
                self.state is not None
                or not 2 <= len(participants) <= self.config.max_participants
                or len(set(participants)) != len(participants)
            ):
                return False
            if set(participants) != set(deposits) or set(participants) != set(
                public_keys
            ):
                return False
            if any(
                not amount(value) or value < self.config.min_deposit
                for value in deposits.values()
            ):
                return False
            self.state = ChannelState(
                self.channel_id,
                list(participants),
                dict(deposits),
                dict(deposits),
                config=deepcopy(self.config),
            )
            self.public_keys = dict(public_keys)
            self._event(ChannelEvent.CREATED)
            return True

    def open_channel(self):
        with self._lock:
            if self.state is None or self.state.status != ChannelStatus.PENDING:
                return False
            self.state.status, self.state.opened_at = (
                ChannelStatus.OPEN,
                int(time.time()),
            )
            self._event(ChannelEvent.OPENED)
            return True

    def update_state(self, update):
        with self._lock:
            if self.state is None or self.state.status != ChannelStatus.OPEN:
                raise InvalidStateUpdateError("Channel is not open")
            update = deepcopy(update)
            valid, errors = StateValidator(self.config).validate_state_update(
                update, self.state, self.public_keys
            )
            if not valid:
                raise InvalidStateUpdateError("; ".join(errors))
            self.state.apply_state_update(update)
            self._event(ChannelEvent.UPDATED)
            return True

    def _close(self, status, reason):
        with self._lock:
            if not self.is_active():
                return False
            self.state.status, self.state.close_reason, self.state.closed_at = (
                status,
                reason,
                int(time.time()),
            )
            self._event(
                ChannelEvent.CLOSED
                if status == ChannelStatus.CLOSED
                else ChannelEvent.EXPIRED
            )
            return True

    def close_channel(self):
        return self._close(ChannelStatus.CLOSED, ChannelCloseReason.COOPERATIVE)

    def expire_channel(self):
        return self._close(ChannelStatus.EXPIRED, ChannelCloseReason.TIMEOUT)

    def freeze_channel(self, reason):
        return self._close(ChannelStatus.FROZEN, ChannelCloseReason.SECURITY_VIOLATION)

    def is_active(self):
        return self.state is not None and self.state.status == ChannelStatus.OPEN

    def get_latest_state(self):
        with self._lock:
            return deepcopy(self.state)

    def get_channel_info(self):
        state = self.get_latest_state()
        return (
            {}
            if state is None
            else {
                "channel_id": str(self.channel_id),
                "status": state.status.value,
                "participants": state.participants,
                "total_deposits": state.get_total_deposits(),
                "total_balances": sum(state.balances.values()),
                "sequence_number": state.sequence_number,
            }
        )


@dataclass
class StateSignature:
    participant: str
    signature: object
    timestamp: int
    nonce: int = 0

    def verify(self, public_key, state_hash):
        try:
            return public_key.verify(self.signature, state_hash)
        except (ValueError, TypeError, AttributeError):
            return False

    def to_dict(self):
        return {
            "participant": self.participant,
            "signature": self.signature.to_hex(),
            "timestamp": self.timestamp,
            "nonce": self.nonce,
        }


@dataclass
class StateTransition:
    from_state: dict
    to_state: dict
    transition_type: StateUpdateType
    validation_rules: list = field(default_factory=list)
    preconditions: dict = field(default_factory=dict)
    postconditions: dict = field(default_factory=dict)

    def validate_preconditions(self, state):
        if not set(self.preconditions) <= {"min_balance"}:
            return False
        required = self.preconditions.get("min_balance")
        return required is None or (
            amount(required.get("amount"))
            and state.balances.get(required.get("participant"), -1)
            >= required["amount"]
        )

    def validate_postconditions(self, state):
        return (
            set(self.postconditions) <= {"balance_conservation"}
            and all(amount(value) for value in state.balances.values())
            and (
                not self.postconditions.get("balance_conservation")
                or sum(state.balances.values())
                == sum(self.from_state.get("balances", {}).values())
            )
        )

    def get_transition_hash(self):
        return hashlib.sha256(
            b"DUBCHANNEL-TRANSITION-1\0"
            + canonical(
                {
                    "from": self.from_state,
                    "to": self.to_state,
                    "type": self.transition_type.value,
                    "preconditions": self.preconditions,
                    "postconditions": self.postconditions,
                    "rules": self.validation_rules,
                }
            )
        ).digest()


class OffChainStateManager:
    def __init__(self, config):
        self.config = config
        self.states, self.pending_updates = {}, {}
        self.validator = StateValidator(config)
        self._lock = threading.RLock()

    def create_channel_state(self, channel_id, participants, deposits):
        with self._lock:
            if str(channel_id) in self.states:
                raise ValueError("Channel already exists")
            state = ChannelState(
                channel_id,
                list(participants),
                dict(deposits),
                dict(deposits),
                config=deepcopy(self.config),
            )
            if (
                not state.validate_balances()
                or len(participants) > self.config.max_participants
                or any(value < self.config.min_deposit for value in deposits.values())
            ):
                raise ValueError("Invalid channel deposits or participants")
            self.states[str(channel_id)] = state
            return state

    def get_channel_state(self, channel_id):
        return self.states.get(str(channel_id))

    def update_channel_state(self, channel_id, update, public_keys):
        with self._lock:
            state = self.get_channel_state(channel_id)
            if state is None:
                return False, ["Unknown channel"]
            valid, errors = self.validator.validate_state_update(
                update, state, public_keys
            )
            if not valid:
                return False, errors
            try:
                state.apply_state_update(update)
            except ValueError as error:
                return False, [str(error)]
            return True, []

    def sign_state_update(self, update, participant, private_key):
        signature = private_key.sign(update.get_hash())
        update.add_signature(participant, signature)
        return StateSignature(
            participant, signature, int(time.time()), update.sequence_number
        )

    def collect_signatures(self, update, participants, private_keys):
        return {
            participant: self.sign_state_update(
                update, participant, private_keys[participant]
            )
            for participant in participants
        }

    def verify_state_consistency(self, channel_id):
        state = self.get_channel_state(channel_id)
        errors = (
            []
            if state is not None and state.validate_balances()
            else ["Balance conservation violated or unknown channel"]
        )
        return not errors, errors

    def resolve_state_conflicts(self, channel_id, states):
        candidates = [
            state
            for state in states
            if str(state.channel_id) == str(channel_id) and state.validate_balances()
        ]
        return (
            deepcopy(max(candidates, key=lambda state: state.sequence_number))
            if candidates
            else None
        )

    def synchronize_states(self, channel_id, remote_states):
        local = self.get_channel_state(channel_id)
        return local is not None and any(
            str(state.channel_id) == str(channel_id)
            and state.sequence_number == local.sequence_number
            and state.deposits == local.deposits
            and state.balances == local.balances
            for state in remote_states
        )

    def export_state(self, channel_id):
        state = self.get_channel_state(channel_id)
        return state.to_dict() if state is not None else None

    def import_state(self, data):
        try:
            state = ChannelState.from_dict(data)
            if (
                state.sequence_number != 0
                or state.status != ChannelStatus.PENDING
                or state.balances != state.deposits
                or len(state.participants) > self.config.max_participants
                or any(
                    value < self.config.min_deposit for value in state.deposits.values()
                )
                or str(state.channel_id) in self.states
            ):
                return False
            state.config = deepcopy(self.config)
            self.states[str(state.channel_id)] = state
            return True
        except (ValueError, TypeError, KeyError):
            return False

    def cleanup_channel(self, channel_id):
        self.pending_updates.pop(channel_id, None)
