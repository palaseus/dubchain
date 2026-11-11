"""Local orchestration of signed channels, snapshots, metrics and audit events.

On-chain settlement and dispute adjudication are unavailable and fail explicitly.
"""

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from ..crypto.hashing import Hash, SHA256Hasher
from ..crypto.signatures import PrivateKey, PublicKey, Signature
from .channel_protocol import (
    ChannelCloseReason,
    ChannelError,
    ChannelConfig,
    ChannelEvent,
    ChannelId,
    ChannelState,
    ChannelStatus,
    StateChannel,
    StateUpdate,
    StateUpdateType,
)
from .dispute_resolution import DisputeEvidence, DisputeManager, OnChainContract
from .off_chain_state import OffChainStateManager, StateValidator
from .security import FraudProof, SecurityEvent, SecurityManager


@dataclass
class ChannelMetrics:
    """Metrics for channel performance monitoring."""

    channel_id: ChannelId
    total_updates: int = 0
    successful_updates: int = 0
    failed_updates: int = 0
    average_update_time: float = 0.0
    total_volume: int = 0
    security_events: int = 0
    disputes_initiated: int = 0
    created_at: int = field(default_factory=lambda: int(time.time()))
    last_update_at: Optional[int] = None

    def update_success(self, update_time: float, volume: int = 0) -> None:
        """Record a successful update."""
        self.total_updates += 1
        self.successful_updates += 1
        self.total_volume += volume
        self.last_update_at = int(time.time())

        # Update average update time
        if self.average_update_time == 0:
            self.average_update_time = update_time
        else:
            self.average_update_time = (self.average_update_time + update_time) / 2

    def update_failure(self) -> None:
        """Record a failed update."""
        self.total_updates += 1
        self.failed_updates += 1

    def record_security_event(self) -> None:
        """Record a security event."""
        self.security_events += 1

    def record_dispute(self) -> None:
        """Record a dispute initiation."""
        self.disputes_initiated += 1

    def get_success_rate(self) -> float:
        """Get the success rate of updates."""
        if self.total_updates == 0:
            return 0.0
        return self.successful_updates / self.total_updates

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "channel_id": self.channel_id.value,
            "total_updates": self.total_updates,
            "successful_updates": self.successful_updates,
            "failed_updates": self.failed_updates,
            "success_rate": self.get_success_rate(),
            "average_update_time": self.average_update_time,
            "total_volume": self.total_volume,
            "security_events": self.security_events,
            "disputes_initiated": self.disputes_initiated,
            "created_at": self.created_at,
            "last_update_at": self.last_update_at,
        }


class ChannelManager:
    """Serialize local signed channel operations; settlement needs an adapter."""

    def __init__(self, config=None, settlement_adapter=None):
        from copy import deepcopy
        import threading

        if settlement_adapter is not None:
            raise ValueError("Settlement adapter integration is not implemented")
        self.config = deepcopy(config or ChannelConfig())
        self.off_chain_manager = OffChainStateManager(self.config)
        self.active_channels, self.channel_metrics, self.participant_channels = (
            {},
            {},
            {},
        )
        self.event_handlers = {event: [] for event in ChannelEvent}
        self.security_manager = ChannelAuditRegistry()
        self.settlement_adapter = settlement_adapter
        self._lock = threading.RLock()

    def _snapshot(self, channel_id, channel):
        self.off_chain_manager.states[str(channel_id)] = channel.get_latest_state()

    def create_channel(
        self, participants, deposits, participant_keys, custom_config=None
    ):
        from copy import deepcopy

        with self._lock:
            channel_id = ChannelId.generate()
            channel = StateChannel(channel_id, deepcopy(custom_config or self.config))
            try:
                if not channel.create_channel(participants, deposits, participant_keys):
                    return False, None, ["Invalid participants, keys or deposits"]
            except (TypeError, ValueError, AttributeError) as error:
                return False, None, [str(error)]
            self.active_channels[channel_id] = channel
            self.channel_metrics[channel_id] = ChannelMetrics(channel_id)
            self._snapshot(channel_id, channel)
            for participant in participants:
                self.participant_channels.setdefault(participant, set()).add(channel_id)
            self._emit_event(ChannelEvent.CREATED, channel_id)
            return True, channel_id, []

    def open_channel(self, channel_id):
        with self._lock:
            channel = self.active_channels.get(channel_id)
            if channel is None or not channel.open_channel():
                return False, ["Channel cannot be opened"]
            self._snapshot(channel_id, channel)
            self._emit_event(ChannelEvent.OPENED, channel_id)
            return True, []

    def update_channel_state(self, channel_id, update, participant_keys):
        with self._lock:
            channel = self.active_channels.get(channel_id)
            if channel is None:
                return False, ["Channel not found"]
            from copy import deepcopy

            update = deepcopy(update)
            started = time.monotonic()
            metrics = self.channel_metrics[channel_id]
            try:
                if set(participant_keys) != set(channel.public_keys) or any(
                    participant_keys[name].to_hex() != key.to_hex()
                    for name, key in channel.public_keys.items()
                ):
                    raise ValueError("Participant public keys differ from pinned keys")
                if update.sequence_number <= channel.state.sequence_number:
                    raise ValueError("Replay or stale sequence number")
                if update.sequence_number > channel.config.max_state_updates:
                    raise ValueError("Channel update limit exceeded")
                channel.update_state(update)
            except (ValueError, TypeError, AttributeError, ChannelError) as error:
                metrics.update_failure()
                metrics.record_security_event()
                self.security_manager.get_channel_security(channel_id).record(
                    str(error)
                )
                return False, [str(error)]
            self._snapshot(channel_id, channel)
            volume = (
                update.state_data.get("amount", 0)
                if update.update_type != StateUpdateType.MULTI_PARTY
                else sum(item["amount"] for item in update.state_data["transfers"])
            )
            metrics.update_success(time.monotonic() - started, volume)
            self._emit_event(ChannelEvent.UPDATED, channel_id)
            return True, []

    def close_channel(self, channel_id, reason="cooperative", final_state=None):
        with self._lock:
            channel = self.active_channels.get(channel_id)
            if channel is None:
                return False, ["Channel not found"]
            if reason != "cooperative" or final_state is not None:
                return False, ["Settlement requires a configured settlement adapter"]
            if not channel.close_channel():
                return False, ["Channel cannot be closed"]
            self._snapshot(channel_id, channel)
            del self.active_channels[channel_id]
            for participant in channel.state.participants:
                channels = self.participant_channels.get(participant, set())
                channels.discard(channel_id)
                if not channels:
                    self.participant_channels.pop(participant, None)
            self._emit_event(ChannelEvent.CLOSED, channel_id)
            return True, []

    def initiate_dispute(self, channel_id, initiator, reason, evidence=None):
        # Never fabricate a deployed contract or successful on-chain dispute.
        return False, None, ["No verified settlement adapter configured"]

    def get_channel_info(self, channel_id):
        from copy import deepcopy

        with self._lock:
            state = self.off_chain_manager.get_channel_state(channel_id)
            if state is None:
                return None
            info = state.to_dict()
            info.update(
                opened_at=state.opened_at,
                closed_at=state.closed_at,
                close_reason=state.close_reason.value if state.close_reason else None,
            )
            info["total_balances"] = sum(state.balances.values())
            info["total_deposits"] = sum(state.deposits.values())
            info["metrics"] = self.channel_metrics[channel_id].to_dict()
            return deepcopy(info)

    def get_channel_metrics(self, channel_id):
        from copy import deepcopy

        with self._lock:
            return deepcopy(self.channel_metrics.get(channel_id))

    def get_participant_channels(self, participant):
        with self._lock:
            return list(self.participant_channels.get(participant, ()))

    def add_event_handler(self, event, handler):
        with self._lock:
            self.event_handlers[event].append(handler)

    def remove_event_handler(self, event, handler):
        with self._lock:
            if handler in self.event_handlers[event]:
                self.event_handlers[event].remove(handler)

    def _emit_event(self, event, channel_id):
        import logging

        for handler in tuple(self.event_handlers[event]):
            try:
                handler(event, channel_id)
            except Exception:
                logging.getLogger(__name__).exception("Channel event handler failed")

    def export_channel_state(self, channel_id):
        with self._lock:
            return self.off_chain_manager.export_state(channel_id)

    def import_channel_state(self, state_data):
        # Imported state lacks pinned participant keys: never activate it.
        return False

    def get_global_metrics(self):
        with self._lock:
            return {
                "total_channels": len(self.active_channels),
                "total_updates": sum(
                    m.total_updates for m in self.channel_metrics.values()
                ),
                "total_volume": sum(
                    m.total_volume for m in self.channel_metrics.values()
                ),
                "total_security_events": sum(
                    m.security_events for m in self.channel_metrics.values()
                ),
            }

    def get_channel_statistics(self):
        return {
            "active_channels": len(self.active_channels),
            "total_participants": len(self.participant_channels),
            "global_metrics": self.get_global_metrics(),
            "config": self.config.to_dict(),
        }


class ChannelAudit:
    def __init__(self):
        from collections import deque

        self.security_events = deque(maxlen=1000)
        self.fraud_proofs = ()

    def record(self, reason):
        self.security_events.append({"reason": reason, "timestamp": time.time()})

    def get_security_events(self):
        return [dict(event) for event in self.security_events]

    def get_fraud_proofs(self):
        # Operation counts and local alerts are not signed equivocation proofs.
        return []

    def detect_byzantine_behavior(self, participant, behavior_pattern):
        self.record("Unverified behavioral report for " + str(participant))
        return None


class ChannelAuditRegistry:
    def __init__(self):
        self._channels = {}

    def get_channel_security(self, channel_id):
        return self._channels.setdefault(channel_id, ChannelAudit())
