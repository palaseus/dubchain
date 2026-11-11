"""
Gossip Protocol Module

This module implements an efficient gossip protocol for message propagation including:
- Epidemic-style message spreading
- Message deduplication and filtering
- Priority-based message routing
- Network topology-aware propagation
- Anti-spam and rate limiting mechanisms
"""

import asyncio
import math
import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import uuid
from collections import defaultdict, deque

from ..errors import NetworkError, ValidationError
from ..logging import get_logger

logger = get_logger(__name__)


class MessageType(Enum):
    """Types of gossip messages."""

    BLOCK = "block"
    TRANSACTION = "transaction"
    CONSENSUS = "consensus"
    PEER_INFO = "peer_info"
    HEARTBEAT = "heartbeat"
    CUSTOM = "custom"
    SYNC_REQUEST = "sync_request"
    SYNC_RESPONSE = "sync_response"
    ANNOUNCEMENT = "announcement"
    QUERY = "query"
    RESPONSE = "response"


class MessagePriority(Enum):
    """Message priority levels."""

    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


class PropagationStrategy(Enum):
    """Message propagation strategies."""

    FLOOD = "flood"
    PUSH = "push"
    PULL = "pull"
    PUSH_PULL = "push_pull"
    ADAPTIVE = "adaptive"


@dataclass
class GossipConfig:
    fanout: int = 3
    interval: float = 1.0
    max_messages: int = 1000
    message_ttl: float = 3600
    max_hops: int = 10
    anti_entropy_interval: float = 60.0
    push_pull_ratio: float = 0.5
    duplicate_detection_window: float = 300
    enable_compression: bool = True
    enable_encryption: bool = True
    max_message_size: int = 1024 * 1024
    metadata: dict = field(default_factory=dict)
    max_peers: int = 50
    message_timeout: int = 30
    propagation_timeout: int = 60
    duplicate_window: int = 300
    rate_limit_per_peer: int = 100
    enable_anti_spam: bool = True
    enable_priority_routing: bool = True
    enable_topology_awareness: bool = True
    heartbeat_interval: int = 30
    peer_discovery_interval: int = 60
    max_retries: int = 3
    retry_delay: float = 1.0

    def __post_init__(self):
        for name, label in (
            ("fanout", "Fanout"),
            ("max_messages", "Max messages"),
            ("max_hops", "Max hops"),
            ("max_message_size", "Max message size"),
            ("max_peers", "Max peers"),
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(label + " must be positive")
        for name, label in (
            ("interval", "Interval"),
            ("message_ttl", "Message TTL"),
            ("duplicate_detection_window", "Duplicate detection window"),
            ("anti_entropy_interval", "Anti entropy interval"),
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(label + " must be positive")
        if (
            not math.isfinite(self.push_pull_ratio)
            or not 0 <= self.push_pull_ratio <= 1
        ):
            raise ValueError("Push-pull ratio must be between 0 and 1")


@dataclass(init=False)
class GossipMessage:
    message_id: str
    message_type: MessageType
    sender_id: str
    content: dict
    timestamp: float
    ttl: float
    hop_count: int
    max_hops: int
    signature: object
    metadata: dict
    priority: MessagePriority

    def __init__(
        self,
        message_id,
        message_type,
        sender_id=None,
        content=None,
        timestamp=None,
        ttl=3600,
        hop_count=0,
        max_hops=10,
        signature=None,
        metadata=None,
        priority=MessagePriority.NORMAL,
        *,
        data=None,
        sender=None,
    ):
        if not isinstance(message_id, str) or not message_id:
            raise ValueError("Message ID cannot be empty")
        sender_id = sender_id if sender_id is not None else sender
        if not isinstance(sender_id, str) or not sender_id:
            raise ValueError("Sender ID cannot be empty")
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("TTL must be positive")
        if type(max_hops) is not int or max_hops <= 0:
            raise ValueError("Max hops must be positive")
        if type(hop_count) is not int or hop_count < 0:
            raise ValueError("Hop count cannot be negative")
        self.message_id, self.message_type = message_id, MessageType(message_type)
        self.sender_id = sender_id
        self.content = (
            content if content is not None else data if data is not None else {}
        )
        self.timestamp = time.time() if timestamp is None else timestamp
        if not math.isfinite(self.timestamp):
            raise ValueError("Message timestamp must be finite")
        self.ttl, self.hop_count, self.max_hops = ttl, hop_count, max_hops
        self.signature, self.metadata, self.priority = (
            signature,
            dict(metadata or {}),
            MessagePriority(priority),
        )

    @property
    def data(self):
        return self.content

    @property
    def sender(self):
        return self.sender_id

    def is_expired(self):
        return self.get_age() > self.ttl

    def get_age(self):
        return max(0, time.time() - self.timestamp)

    def get_remaining_ttl(self):
        return max(0, self.ttl - self.get_age())

    def can_hop(self):
        return not self.is_expired() and self.hop_count < self.max_hops

    def increment_hop(self):
        if self.can_hop():
            self.hop_count += 1

    def to_dict(self):
        return {
            "message_id": self.message_id,
            "message_type": self.message_type.value,
            "sender_id": self.sender_id,
            "content": self.content,
            "timestamp": self.timestamp,
            "ttl": self.ttl,
            "hop_count": self.hop_count,
            "max_hops": self.max_hops,
            "signature": self.signature,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass
class MessageFilter:
    """Message filtering criteria."""

    message_types: Set[MessageType] = field(default_factory=set)
    priority_threshold: MessagePriority = MessagePriority.LOW
    sender_whitelist: Set[str] = field(default_factory=set)
    sender_blacklist: Set[str] = field(default_factory=set)
    content_filters: List[str] = field(default_factory=list)
    max_message_size: int = 1024 * 1024  # 1MB


@dataclass
class PropagationMetrics:
    """Metrics for message propagation."""

    messages_sent: int = 0
    messages_received: int = 0
    messages_dropped: int = 0
    duplicate_messages: int = 0
    propagation_time: float = 0.0
    network_coverage: float = 0.0
    bandwidth_used: int = 0


class MessageDeduplicator:
    """Handles message deduplication."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize message deduplicator."""
        self.config = config
        self.seen_messages: Dict[str, float] = {}
        self.message_cache_size = config.get("cache_size", 10000)
        self.cache_ttl = config.get("cache_ttl", 3600)  # 1 hour
        logger.info("Initialized message deduplicator")

    def is_duplicate(self, message: GossipMessage) -> bool:
        """Check if message is a duplicate."""
        try:
            current_time = time.time()
            message_id = message.message_id

            # Check if we've seen this message recently
            if message_id in self.seen_messages:
                last_seen = self.seen_messages[message_id]
                if current_time - last_seen < self.cache_ttl:
                    return True

            # Add to seen messages
            self.seen_messages[message_id] = current_time

            # Clean up old entries
            self._cleanup_cache()

            return False

        except Exception as e:
            logger.error(f"Error checking message duplication: {e}")
            return False

    def _cleanup_cache(self) -> None:
        """Clean up old cache entries."""
        try:
            current_time = time.time()

            # Remove expired entries
            expired_keys = [
                key
                for key, timestamp in self.seen_messages.items()
                if current_time - timestamp > self.cache_ttl
            ]

            for key in expired_keys:
                del self.seen_messages[key]

            # If still too large, remove oldest entries
            if len(self.seen_messages) > self.message_cache_size:
                sorted_items = sorted(self.seen_messages.items(), key=lambda x: x[1])
                items_to_remove = len(self.seen_messages) - self.message_cache_size

                for key, _ in sorted_items[:items_to_remove]:
                    del self.seen_messages[key]

        except Exception as e:
            logger.error(f"Error cleaning up message cache: {e}")

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cache_size": len(self.seen_messages),
            "max_cache_size": self.message_cache_size,
            "cache_ttl": self.cache_ttl,
        }


class MessageRouter:
    """Routes messages based on network topology and priority."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize message router."""
        self.config = config
        self.peer_weights: Dict[str, float] = {}
        self.message_queues: Dict[MessagePriority, deque] = {
            priority: deque() for priority in MessagePriority
        }
        self.routing_strategy = PropagationStrategy(config.get("strategy", "adaptive"))
        logger.info("Initialized message router")

    def add_peer(self, peer_id: str, weight: float = 1.0) -> None:
        """Add peer to routing table."""
        self.peer_weights[peer_id] = weight
        logger.debug(f"Added peer {peer_id} with weight {weight}")

    def remove_peer(self, peer_id: str) -> None:
        """Remove peer from routing table."""
        if peer_id in self.peer_weights:
            del self.peer_weights[peer_id]
            logger.debug(f"Removed peer {peer_id}")

    def select_peers_for_propagation(
        self, message: GossipMessage, available_peers: List[str], max_peers: int = 3
    ) -> List[str]:
        """Select peers for message propagation."""
        try:
            if not available_peers:
                return []

            # Filter peers based on message type and priority
            eligible_peers = self._filter_eligible_peers(message, available_peers)

            if not eligible_peers:
                return []

            # Select peers based on strategy
            if self.routing_strategy == PropagationStrategy.FLOOD:
                return eligible_peers[:max_peers]
            elif self.routing_strategy == PropagationStrategy.PUSH:
                return self._select_push_peers(eligible_peers, max_peers)
            elif self.routing_strategy == PropagationStrategy.PULL:
                return self._select_pull_peers(eligible_peers, max_peers)
            elif self.routing_strategy == PropagationStrategy.PUSH_PULL:
                return self._select_push_pull_peers(eligible_peers, max_peers)
            elif self.routing_strategy == PropagationStrategy.ADAPTIVE:
                return self._select_adaptive_peers(message, eligible_peers, max_peers)
            else:
                return eligible_peers[:max_peers]

        except Exception as e:
            logger.error(f"Error selecting peers for propagation: {e}")
            return []

    def _filter_eligible_peers(
        self, message: GossipMessage, peers: List[str]
    ) -> List[str]:
        """Filter peers eligible for receiving the message."""
        try:
            eligible = []

            for peer_id in peers:
                # Check if peer has weight (is active)
                if peer_id not in self.peer_weights:
                    continue

                # Check message-specific filters
                if self._is_peer_eligible_for_message(message, peer_id):
                    eligible.append(peer_id)

            return eligible

        except Exception as e:
            logger.error(f"Error filtering eligible peers: {e}")
            return []

    def _is_peer_eligible_for_message(
        self, message: GossipMessage, peer_id: str
    ) -> bool:
        """Check if peer is eligible for specific message."""
        try:
            # Check message type restrictions
            if message.message_type == MessageType.CONSENSUS:
                # Only send consensus messages to validators
                return self.peer_weights.get(peer_id, 0) > 0.5

            # Check priority-based routing
            if message.priority == MessagePriority.CRITICAL:
                # Send critical messages to high-weight peers
                return self.peer_weights.get(peer_id, 0) > 0.3

            return True

        except Exception as e:
            logger.error(f"Error checking peer eligibility: {e}")
            return False

    def _select_push_peers(self, peers: List[str], max_peers: int) -> List[str]:
        """Select peers for push-based propagation."""
        try:
            # Sort by weight (descending)
            sorted_peers = sorted(
                peers, key=lambda p: self.peer_weights.get(p, 0), reverse=True
            )
            return sorted_peers[:max_peers]

        except Exception as e:
            logger.error(f"Error selecting push peers: {e}")
            return peers[:max_peers]

    def _select_pull_peers(self, peers: List[str], max_peers: int) -> List[str]:
        """Select peers for pull-based propagation."""
        try:
            # Select peers with lower weights (to balance load)
            sorted_peers = sorted(peers, key=lambda p: self.peer_weights.get(p, 0))
            return sorted_peers[:max_peers]

        except Exception as e:
            logger.error(f"Error selecting pull peers: {e}")
            return peers[:max_peers]

    def _select_push_pull_peers(self, peers: List[str], max_peers: int) -> List[str]:
        """Select peers for push-pull propagation."""
        try:
            # Mix of high and low weight peers
            sorted_peers = sorted(
                peers, key=lambda p: self.peer_weights.get(p, 0), reverse=True
            )

            push_count = max_peers // 2
            pull_count = max_peers - push_count

            selected = sorted_peers[:push_count]  # High weight peers
            selected.extend(sorted_peers[-pull_count:])  # Low weight peers

            return selected[:max_peers]

        except Exception as e:
            logger.error(f"Error selecting push-pull peers: {e}")
            return peers[:max_peers]

    def _select_adaptive_peers(
        self, message: GossipMessage, peers: List[str], max_peers: int
    ) -> List[str]:
        """Select peers using adaptive strategy."""
        try:
            # Adaptive strategy based on message characteristics
            if message.priority == MessagePriority.CRITICAL:
                return self._select_push_peers(peers, max_peers)
            elif message.message_type == MessageType.HEARTBEAT:
                return self._select_pull_peers(peers, max_peers)
            else:
                return self._select_push_pull_peers(peers, max_peers)

        except Exception as e:
            logger.error(f"Error selecting adaptive peers: {e}")
            return peers[:max_peers]

    def queue_message(self, message: GossipMessage) -> None:
        """Queue message for propagation."""
        try:
            self.message_queues[message.priority].append(message)
            logger.debug(
                f"Queued message {message.message_id} with priority {message.priority}"
            )

        except Exception as e:
            logger.error(f"Error queuing message: {e}")

    def get_next_message(self) -> Optional[GossipMessage]:
        """Get next message from queue (priority order)."""
        try:
            # Process messages in priority order
            for priority in [
                MessagePriority.CRITICAL,
                MessagePriority.HIGH,
                MessagePriority.NORMAL,
                MessagePriority.LOW,
            ]:
                if self.message_queues[priority]:
                    return self.message_queues[priority].popleft()

            return None

        except Exception as e:
            logger.error(f"Error getting next message: {e}")
            return None

    def get_queue_stats(self) -> Dict[str, int]:
        """Get message queue statistics."""
        return {
            priority.name: len(queue) for priority, queue in self.message_queues.items()
        }


class AntiSpamFilter:
    """Anti-spam and rate limiting for gossip messages."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize anti-spam filter."""
        self.config = config
        self.sender_rates: Dict[str, deque] = defaultdict(deque)
        self.message_rates: Dict[str, deque] = defaultdict(deque)
        self.blocked_senders: Set[str] = set()

        # Rate limiting parameters
        self.max_messages_per_second = config.get("max_messages_per_second", 10)
        self.max_messages_per_minute = config.get("max_messages_per_minute", 100)
        self.block_duration = config.get("block_duration", 300)  # 5 minutes

        logger.info("Initialized anti-spam filter")

    def is_allowed(self, message: GossipMessage) -> Tuple[bool, str]:
        """Check if message is allowed (not spam)."""
        try:
            sender = message.sender
            current_time = time.time()

            # Check if sender is blocked
            if sender in self.blocked_senders:
                return False, "Sender is blocked"

            # Check sender rate limits
            if not self._check_sender_rate_limit(sender, current_time):
                self._block_sender(sender)
                return False, "Sender rate limit exceeded"

            # Check message type rate limits
            message_type = message.message_type.value
            if not self._check_message_type_rate_limit(message_type, current_time):
                return False, "Message type rate limit exceeded"

            # Check message size
            message_size = len(json.dumps(message.data))
            max_size = self.config.get("max_message_size", 1024 * 1024)
            if message_size > max_size:
                return False, "Message too large"

            return True, "Allowed"

        except Exception as e:
            logger.error(f"Error checking message allowance: {e}")
            return False, "Error checking message"

    def _check_sender_rate_limit(self, sender: str, current_time: float) -> bool:
        """Check sender rate limits."""
        try:
            # Clean old timestamps
            self._cleanup_timestamps(self.sender_rates[sender], current_time)

            # Check per-second limit
            recent_messages = [
                t for t in self.sender_rates[sender] if current_time - t < 1.0
            ]
            if len(recent_messages) >= self.max_messages_per_second:
                return False

            # Check per-minute limit
            recent_messages = [
                t for t in self.sender_rates[sender] if current_time - t < 60.0
            ]
            if len(recent_messages) >= self.max_messages_per_minute:
                return False

            # Add current timestamp
            self.sender_rates[sender].append(current_time)

            return True

        except Exception as e:
            logger.error(f"Error checking sender rate limit: {e}")
            return False

    def _check_message_type_rate_limit(
        self, message_type: str, current_time: float
    ) -> bool:
        """Check message type rate limits."""
        try:
            # Clean old timestamps
            self._cleanup_timestamps(self.message_rates[message_type], current_time)

            # Check per-minute limit for message type
            max_per_minute = self.config.get("max_per_message_type_per_minute", 50)
            recent_messages = [
                t for t in self.message_rates[message_type] if current_time - t < 60.0
            ]

            if len(recent_messages) >= max_per_minute:
                return False

            # Add current timestamp
            self.message_rates[message_type].append(current_time)

            return True

        except Exception as e:
            logger.error(f"Error checking message type rate limit: {e}")
            return False

    def _cleanup_timestamps(self, timestamps: deque, current_time: float) -> None:
        """Clean up old timestamps."""
        try:
            cutoff_time = current_time - 300  # Keep last 5 minutes
            while timestamps and timestamps[0] < cutoff_time:
                timestamps.popleft()

        except Exception as e:
            logger.error(f"Error cleaning up timestamps: {e}")

    def _block_sender(self, sender: str) -> None:
        """Block a sender temporarily."""
        try:
            self.blocked_senders.add(sender)
            logger.warning(f"Blocked sender {sender} for spam")

            # Schedule unblock
            asyncio.create_task(self._unblock_sender_after_delay(sender))

        except Exception as e:
            logger.error(f"Error blocking sender: {e}")

    async def _unblock_sender_after_delay(self, sender: str) -> None:
        """Unblock sender after delay."""
        try:
            await asyncio.sleep(self.block_duration)
            self.blocked_senders.discard(sender)
            logger.info(f"Unblocked sender {sender}")

        except Exception as e:
            logger.error(f"Error unblocking sender: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get anti-spam filter statistics."""
        return {
            "blocked_senders": len(self.blocked_senders),
            "active_senders": len(self.sender_rates),
            "active_message_types": len(self.message_rates),
        }


class LegacyGossipProtocol:
    """Main gossip protocol implementation."""

    def __init__(self, config: Dict[str, Any], peer_manager):
        """Initialize gossip protocol."""
        self.config = config
        self.peer_manager = peer_manager

        # Initialize components
        self.deduplicator = MessageDeduplicator(config.get("deduplication", {}))
        self.router = MessageRouter(config.get("routing", {}))
        self.anti_spam = AntiSpamFilter(config.get("anti_spam", {}))

        # Message filters
        self.message_filter = MessageFilter()

        # Metrics
        self.metrics = PropagationMetrics()

        # Propagation settings
        self.max_propagation_hops = config.get("max_propagation_hops", 10)
        self.propagation_timeout = config.get("propagation_timeout", 30)

        logger.info("Initialized gossip protocol")

    async def propagate_message(
        self, message: GossipMessage, exclude_peers: Set[str] = None
    ) -> bool:
        """Propagate a message through the network."""
        try:
            exclude_peers = exclude_peers or set()

            # Check if message is allowed
            allowed, reason = self.anti_spam.is_allowed(message)
            if not allowed:
                logger.warning(f"Message {message.message_id} blocked: {reason}")
                self.metrics.messages_dropped += 1
                return False

            # Check if message is duplicate
            if self.deduplicator.is_duplicate(message):
                logger.debug(f"Duplicate message {message.message_id} dropped")
                self.metrics.duplicate_messages += 1
                return False

            # Apply message filter
            if not self._passes_filter(message):
                logger.debug(f"Message {message.message_id} filtered out")
                self.metrics.messages_dropped += 1
                return False

            # Get available peers
            available_peers = [
                peer_id
                for peer_id in self.peer_manager.get_connected_peers()
                if peer_id not in exclude_peers and peer_id != message.sender
            ]

            if not available_peers:
                logger.debug(f"No peers available for message {message.message_id}")
                return False

            # Select peers for propagation
            selected_peers = self.router.select_peers_for_propagation(
                message,
                available_peers,
                max_peers=self.config.get("max_propagation_peers", 3),
            )

            if not selected_peers:
                logger.debug(f"No peers selected for message {message.message_id}")
                return False

            # Propagate to selected peers
            propagation_tasks = []
            for peer_id in selected_peers:
                task = self._send_to_peer(peer_id, message)
                propagation_tasks.append(task)

            # Wait for propagation to complete
            results = await asyncio.gather(*propagation_tasks, return_exceptions=True)

            # Count successful propagations
            successful = sum(1 for result in results if result is True)

            # Update metrics
            self.metrics.messages_sent += len(selected_peers)
            self.metrics.network_coverage = (
                successful / len(selected_peers) if selected_peers else 0
            )

            logger.info(
                f"Propagated message {message.message_id} to {successful}/{len(selected_peers)} peers"
            )
            return successful > 0

        except Exception as e:
            logger.error(f"Error propagating message {message.message_id}: {e}")
            return False

    async def _send_to_peer(self, peer_id: str, message: GossipMessage) -> bool:
        """Send message to a specific peer."""
        try:
            # Create gossip message
            gossip_data = {
                "type": "gossip_message",
                "message": {
                    "message_id": message.message_id,
                    "message_type": message.message_type.value,
                    "priority": message.priority.value,
                    "data": message.data,
                    "sender": message.sender,
                    "timestamp": message.timestamp,
                    "ttl": message.ttl,
                    "signature": message.signature,
                    "metadata": message.metadata,
                },
            }

            # Send message
            success = await self.peer_manager.send_message(peer_id, gossip_data)

            if success:
                logger.debug(
                    f"Sent gossip message {message.message_id} to peer {peer_id}"
                )
            else:
                logger.warning(
                    f"Failed to send gossip message {message.message_id} to peer {peer_id}"
                )

            return success

        except Exception as e:
            logger.error(f"Error sending message to peer {peer_id}: {e}")
            return False

    async def handle_received_message(
        self, peer_id: str, message_data: Dict[str, Any]
    ) -> bool:
        """Handle received gossip message."""
        try:
            if message_data.get("type") != "gossip_message":
                return False

            message_info = message_data["message"]

            # Create GossipMessage object
            message = GossipMessage(
                message_id=message_info["message_id"],
                message_type=MessageType(message_info["message_type"]),
                priority=MessagePriority(message_info["priority"]),
                data=message_info["data"],
                sender=message_info["sender"],
                timestamp=message_info["timestamp"],
                ttl=message_info["ttl"],
                signature=message_info.get("signature"),
                metadata=message_info.get("metadata", {}),
            )

            # Check TTL
            if message.ttl <= 0:
                logger.debug(f"Message {message.message_id} TTL expired")
                return False

            # Decrement TTL
            message.ttl -= 1

            # Update metrics
            self.metrics.messages_received += 1

            # Check if we should propagate further
            if message.ttl > 0:
                # Add current peer to exclude list
                exclude_peers = {peer_id, message.sender}

                # Propagate message
                await self.propagate_message(message, exclude_peers)

            logger.debug(
                f"Handled gossip message {message.message_id} from peer {peer_id}"
            )
            return True

        except Exception as e:
            logger.error(f"Error handling received message from peer {peer_id}: {e}")
            return False

    def _passes_filter(self, message: GossipMessage) -> bool:
        """Check if message passes the filter."""
        try:
            # Check message type
            if (
                self.message_filter.message_types
                and message.message_type not in self.message_filter.message_types
            ):
                return False

            # Check priority threshold
            if message.priority.value < self.message_filter.priority_threshold.value:
                return False

            # Check sender whitelist
            if (
                self.message_filter.sender_whitelist
                and message.sender not in self.message_filter.sender_whitelist
            ):
                return False

            # Check sender blacklist
            if message.sender in self.message_filter.sender_blacklist:
                return False

            # Check message size
            message_size = len(json.dumps(message.data))
            if message_size > self.message_filter.max_message_size:
                return False

            return True

        except Exception as e:
            logger.error(f"Error checking message filter: {e}")
            return False

    def set_message_filter(self, filter_config: MessageFilter) -> None:
        """Set message filter configuration."""
        self.message_filter = filter_config
        logger.info("Updated message filter configuration")

    def get_propagation_metrics(self) -> PropagationMetrics:
        """Get propagation metrics."""
        return self.metrics

    def get_deduplicator_stats(self) -> Dict[str, Any]:
        """Get deduplicator statistics."""
        return self.deduplicator.get_cache_stats()

    def get_router_stats(self) -> Dict[str, int]:
        """Get router statistics."""
        return self.router.get_queue_stats()

    def get_anti_spam_stats(self) -> Dict[str, Any]:
        """Get anti-spam filter statistics."""
        return self.anti_spam.get_stats()


__all__ = [
    "GossipProtocol",
    "MessageDeduplicator",
    "MessageRouter",
    "AntiSpamFilter",
    "GossipMessage",
    "MessageFilter",
    "PropagationMetrics",
    "MessageType",
    "MessagePriority",
    "PropagationStrategy",
]


class GossipProtocol:
    """Bounded epidemic message store; transport security belongs to the peer.

    Messages are untrusted input. Encryption and compression configuration flags
    are transport preferences, not claims that this layer encrypts payloads.
    """

    def __init__(self, config, node_id):
        self.config = config
        self.node_id = node_id
        self.peers = {}
        self.messages = {}
        self.message_history = []
        self.duplicate_cache = {}
        self.message_handlers = {}
        self.gossip_task = self.anti_entropy_task = None
        self.running = False

    def add_peer(self, peer):
        self.peers[peer.get_peer_id()] = peer

    def remove_peer(self, peer_id):
        self.peers.pop(peer_id, None)

    def add_message_handler(self, message_type, handler):
        self.message_handlers[MessageType(message_type)] = handler

    def _generate_message_id(self):
        return uuid.uuid4().hex[:16]

    def _new_message(self, message_type, content):
        return GossipMessage(
            self._generate_message_id(),
            message_type,
            self.node_id,
            content,
            ttl=self.config.message_ttl,
            max_hops=self.config.max_hops,
        )

    async def broadcast_message(self, message_type, content):
        message = self._new_message(message_type, content)
        self._encode(message)
        await self._store_message(message)
        await self._broadcast_to_peers(message)
        return message.message_id

    async def send_message_to_peer(self, peer_id, message_type, content):
        if peer_id not in self.peers:
            return False
        message = self._new_message(message_type, content)
        self._encode(message)
        await self._store_message(message)
        return await self._send_message_to_peer(self.peers[peer_id], message)

    def _encode(self, message):
        data = json.dumps(message.to_dict(), allow_nan=False).encode()
        if len(data) > self.config.max_message_size:
            raise ValueError("Gossip message exceeds size limit")
        return data

    async def handle_incoming_message(self, peer, data):
        import inspect

        try:
            if (
                len(json.dumps(data, allow_nan=False).encode())
                > self.config.max_message_size
            ):
                return False
            message = GossipMessage.from_dict(data)
            if (
                message.timestamp > time.time() + 60
                or message.ttl > self.config.message_ttl
                or message.max_hops > self.config.max_hops
            ):
                return False
        except (ValueError, TypeError, KeyError):
            return False
        if message.is_expired() or await self._is_duplicate(message.message_id):
            return False
        await self._store_message(message)
        handler = self.message_handlers.get(message.message_type)
        if handler:
            result = handler(message)
            if inspect.isawaitable(result):
                await result
        if message.can_hop():
            await self._forward_message(message, exclude_peer=peer.get_peer_id())
        return True

    async def get_peer_messages(self, peer_id):
        return [
            m for m in self.messages.values() if m.sender_id != peer_id and m.can_hop()
        ]

    async def sync_with_peer(self, peer_id):
        peer = self.peers.get(peer_id)
        if peer is None:
            return False
        try:
            return bool(
                await peer.send_message(
                    json.dumps(
                        {"type": "gossip_sync", "message_ids": list(self.messages)}
                    ).encode()
                )
            )
        except Exception:
            logger.exception("Gossip synchronization failed")
            return False

    def _select_peers_for_gossip(self):
        import random

        peers = [p for p in self.peers.values() if p.is_connected()]
        return random.sample(peers, min(len(peers), self.config.fanout))

    async def _gossip_to_peer(self, peer):
        for message in await self.get_peer_messages(peer.get_peer_id()):
            await self._send_message_to_peer(peer, message)

    async def _broadcast_to_peers(self, message):
        for peer in list(self.peers.values()):
            if peer.is_connected():
                await self._send_message_to_peer(peer, message)

    async def _forward_message(self, message, exclude_peer=None):
        from dataclasses import replace

        if not message.can_hop():
            return
        # Each outgoing copy advances one hop; local storage retains its received value.
        forwarded = (
            replace(message, hop_count=message.hop_count + 1)
            if isinstance(message, GossipMessage)
            else message
        )
        for peer in self._select_peers_for_gossip():
            if peer.get_peer_id() != exclude_peer:
                await self._send_message_to_peer(peer, forwarded)

    async def _send_message_to_peer(self, peer, message):
        try:
            return bool(await peer.send_message(self._encode(message)))
        except Exception:
            logger.exception("Gossip send failed")
            return False

    async def _store_message(self, message):
        self.messages[message.message_id] = message
        self.message_history.append(message.message_id)
        self.duplicate_cache[message.message_id] = time.time()
        await self._cleanup_messages()

    async def _is_duplicate(self, message_id):
        return (
            message_id in self.messages
            or time.time() - self.duplicate_cache.get(message_id, float("-inf"))
            <= self.config.duplicate_detection_window
        )

    async def _cleanup_messages(self):
        now = time.time()
        for message_id, message in list(self.messages.items()):
            if message.is_expired():
                self.messages.pop(message_id, None)
        while len(self.messages) > self.config.max_messages:
            self.messages.pop(next(iter(self.messages)))
        self.message_history[:] = [
            mid for mid in self.message_history if mid in self.messages
        ][-self.config.max_messages :]
        self.duplicate_cache = {
            mid: timestamp
            for mid, timestamp in self.duplicate_cache.items()
            if now - timestamp <= self.config.duplicate_detection_window
        }
        while len(self.duplicate_cache) > self.config.max_messages:
            self.duplicate_cache.pop(next(iter(self.duplicate_cache)))

    async def start(self):
        if self.running:
            return
        self.running = True
        self.gossip_task = asyncio.create_task(self._run(False))
        self.anti_entropy_task = asyncio.create_task(self._run(True))

    async def stop(self):
        self.running = False
        tasks = [t for t in (self.gossip_task, self.anti_entropy_task) if t]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.gossip_task = self.anti_entropy_task = None

    async def _run(self, anti_entropy):
        while self.running:
            await asyncio.sleep(
                self.config.anti_entropy_interval
                if anti_entropy
                else self.config.interval
            )
            await self._cleanup_messages()
            for peer in self._select_peers_for_gossip():
                if anti_entropy:
                    await self.sync_with_peer(peer.get_peer_id())
                else:
                    await self._gossip_to_peer(peer)

    def get_stats(self):
        from dataclasses import asdict

        return {
            "node_id": self.node_id,
            "peers_count": len(self.peers),
            "messages_count": len(self.messages),
            "message_history_count": len(self.message_history),
            "duplicate_cache_count": len(self.duplicate_cache),
            "running": self.running,
            "config": asdict(self.config),
        }

    def __repr__(self):
        return f"GossipProtocol(node_id={self.node_id}, peers={len(self.peers)}, messages={len(self.messages)}, running={self.running})"

    __str__ = __repr__
