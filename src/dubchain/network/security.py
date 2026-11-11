"""Bounded peer authentication, authenticated encryption and connection admission.

These primitives require trusted peer keys and shared high-entropy encryption
keys. They do not negotiate keys or replace authenticated TLS on public networks.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
import ipaddress
import math
import secrets
import threading
import time
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..crypto.signatures import PublicKey, Signature
from .peer import PeerInfo


class SecurityLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    MAXIMUM = "maximum"


@dataclass
class SecurityConfig:
    security_level: SecurityLevel = SecurityLevel.HIGH
    enable_peer_authentication: bool = True
    enable_message_encryption: bool = True
    enable_ddos_protection: bool = True
    max_connections_per_ip: int = 10
    connection_rate_limit: float = 5.0  # accepted attempts/second, 60-second window
    max_tracked_peers: int = 10000
    challenge_ttl: float = 30.0
    authentication_ttl: float = 300.0
    max_message_size: int = 1024 * 1024
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.security_level = SecurityLevel(self.security_level)
        for name in ("max_connections_per_ip", "max_tracked_peers", "max_message_size"):
            value = getattr(self, name)
            if type(value) is not int or value < (
                0 if name == "max_connections_per_ip" else 1
            ):
                raise ValueError(f"Invalid {name}")
        for name in ("connection_rate_limit", "challenge_ttl", "authentication_ttl"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or value < (0 if name == "connection_rate_limit" else 0.001)
            ):
                raise ValueError(f"Invalid {name}")


def _public_key(info):
    value = info.public_key
    return PublicKey.from_hex(value if isinstance(value, str) else value.to_hex())


class PeerAuthenticator:
    """Single-use challenges bound to a trusted peer ID and pinned public key."""

    DOMAIN = b"DUBCHAIN-PEER-AUTH-1\0"

    def __init__(self, config: SecurityConfig):
        self.config = config
        self.authenticated_peers = OrderedDict()
        self._pending = OrderedDict()
        self._lock = threading.RLock()

    @classmethod
    def challenge_message(cls, peer_id: str, challenge: bytes) -> bytes:
        if not isinstance(peer_id, str) or not 0 < len(peer_id.encode()) <= 256:
            raise ValueError("Invalid peer ID")
        if not isinstance(challenge, bytes) or len(challenge) != 32:
            raise ValueError("Challenge must contain 32 bytes")
        identity = peer_id.encode()
        return cls.DOMAIN + len(identity).to_bytes(2, "big") + identity + challenge

    @classmethod
    def sign_challenge(cls, peer_id, challenge, private_key):
        return private_key.sign(cls.challenge_message(peer_id, challenge))

    def _expire(self):
        now = time.monotonic()
        for mapping in (self._pending, self.authenticated_peers):
            for peer_id, record in list(mapping.items()):
                if record["expires_at"] <= now:
                    del mapping[peer_id]

    def issue_challenge(self, peer_info: PeerInfo) -> bytes:
        if not self.config.enable_peer_authentication:
            raise ValueError("Peer authentication is disabled")
        key = _public_key(peer_info)
        challenge = secrets.token_bytes(32)
        self.challenge_message(peer_info.peer_id, challenge)
        with self._lock:
            self._expire()
            if (
                peer_info.peer_id not in self._pending
                and len(self._pending) >= self.config.max_tracked_peers
            ):
                raise ValueError("Pending authentication capacity exhausted")
            self._pending[peer_info.peer_id] = {
                "challenge": challenge,
                "public_key": key,
                "expires_at": time.monotonic() + self.config.challenge_ttl,
            }
        return challenge

    def authenticate_peer(self, peer_info, challenge, signature=None):
        if not self.config.enable_peer_authentication:
            return False
        with self._lock:
            self._expire()
            pending = self._pending.pop(peer_info.peer_id, None)
            if pending is None:
                return False
            try:
                if not isinstance(challenge, bytes) or not secrets.compare_digest(
                    pending["challenge"], challenge
                ):
                    return False
                if (
                    _public_key(peer_info).to_bytes()
                    != pending["public_key"].to_bytes()
                ):
                    return False
                message = self.challenge_message(peer_info.peer_id, challenge)
                if isinstance(signature, bytes):
                    signature = Signature.from_bytes(signature, message)
                elif isinstance(signature, str):
                    signature = Signature.from_hex(signature, message)
                if not isinstance(signature, Signature):
                    signature = Signature.from_bytes(signature.to_bytes(), message)
                if not pending["public_key"].verify(signature, message):
                    return False
            except (ValueError, TypeError, AttributeError):
                return False
            if len(self.authenticated_peers) >= self.config.max_tracked_peers:
                self.authenticated_peers.popitem(last=False)
            self.authenticated_peers[peer_info.peer_id] = {
                "public_key": pending["public_key"].to_hex(),
                "expires_at": time.monotonic() + self.config.authentication_ttl,
            }
            return True

    def is_peer_authenticated(self, peer_id):
        with self._lock:
            self._expire()
            return peer_id in self.authenticated_peers

    def revoke_peer(self, peer_id):
        with self._lock:
            self._pending.pop(peer_id, None)
            self.authenticated_peers.pop(peer_id, None)


class MessageEncryption:
    """Versioned AES-256-GCM envelopes; legacy XOR messages are rejected."""

    HEADER = b"DUBAEAD1"

    def __init__(self, config: SecurityConfig):
        self.config = config

    @staticmethod
    def generate_key():
        return AESGCM.generate_key(bit_length=256)

    def _cipher(self, key):
        if not self.config.enable_message_encryption:
            raise ValueError("Message encryption is disabled")
        if not isinstance(key, bytes) or len(key) != 32:
            raise ValueError("A 32-byte random encryption key is required")
        return AESGCM(key)

    def encrypt_message(
        self, message: bytes, key: bytes, associated_data: bytes = b""
    ) -> bytes:
        cipher = self._cipher(key)
        if (
            not isinstance(message, bytes)
            or len(message) > self.config.max_message_size
        ):
            raise ValueError("Invalid message or message size limit exceeded")
        if not isinstance(associated_data, bytes) or len(associated_data) > 4096:
            raise ValueError("Invalid associated data")
        nonce = secrets.token_bytes(12)
        return (
            self.HEADER
            + nonce
            + cipher.encrypt(nonce, message, self.HEADER + associated_data)
        )

    def decrypt_message(
        self, encrypted_message: bytes, key: bytes, associated_data: bytes = b""
    ) -> bytes:
        cipher = self._cipher(key)
        overhead = len(self.HEADER) + 12 + 16
        if (
            not isinstance(encrypted_message, bytes)
            or not overhead
            <= len(encrypted_message)
            <= self.config.max_message_size + overhead
        ):
            raise ValueError("Invalid encrypted message length")
        if not encrypted_message.startswith(self.HEADER):
            raise ValueError("Unsupported encrypted message format")
        if not isinstance(associated_data, bytes) or len(associated_data) > 4096:
            raise ValueError("Invalid associated data")
        nonce = encrypted_message[len(self.HEADER) : len(self.HEADER) + 12]
        try:
            return cipher.decrypt(
                nonce,
                encrypted_message[len(self.HEADER) + 12 :],
                self.HEADER + associated_data,
            )
        except InvalidTag as error:
            raise ValueError("Encrypted message authentication failed") from error


class DDoSProtection:
    """Atomic connection admission and bounded rolling-window accounting."""

    def __init__(self, config: SecurityConfig):
        self.config = config
        self.connection_counts = {}
        self.rate_limits = {}
        self._lock = threading.RLock()

    @staticmethod
    def _ip(value):
        return str(ipaddress.ip_address(value))

    def _expire(self, now):
        for ip, timestamps in list(self.rate_limits.items()):
            recent = [stamp for stamp in timestamps if now - stamp < 60]
            if recent:
                self.rate_limits[ip] = recent
            else:
                self.rate_limits.pop(ip, None)

    def check_connection_limit(self, ip_address):
        with self._lock:
            return (
                self.connection_counts.get(self._ip(ip_address), 0)
                < self.config.max_connections_per_ip
            )

    def check_rate_limit(self, ip_address):
        with self._lock:
            ip = self._ip(ip_address)
            now = time.monotonic()
            self._expire(now)
            if (
                ip not in self.rate_limits
                and len(self.rate_limits) >= self.config.max_tracked_peers
            ):
                return False
            timestamps = self.rate_limits.get(ip, [])
            if len(timestamps) >= self.config.connection_rate_limit * 60:
                return False
            self.rate_limits.setdefault(ip, []).append(now)
            return True

    def acquire_connection(self, ip_address):
        with self._lock:
            ip = self._ip(ip_address)
            if not self.check_rate_limit(ip) or not self.check_connection_limit(ip):
                return False
            if (
                ip not in self.connection_counts
                and len(self.connection_counts) >= self.config.max_tracked_peers
            ):
                return False
            self.connection_counts[ip] = self.connection_counts.get(ip, 0) + 1
            return True

    def release_connection(self, ip_address):
        with self._lock:
            ip = self._ip(ip_address)
            count = self.connection_counts.get(ip, 0)
            if count <= 1:
                self.connection_counts.pop(ip, None)
            else:
                self.connection_counts[ip] = count - 1


class NetworkSecurity:
    def __init__(self, config: SecurityConfig):
        self.config = config
        self.authenticator = PeerAuthenticator(config)
        self.encryption = MessageEncryption(config)
        self.ddos_protection = DDoSProtection(config)

    def issue_challenge(self, peer_info):
        return self.authenticator.issue_challenge(peer_info)

    def authenticate_peer(self, peer_info, challenge, signature=None):
        return self.authenticator.authenticate_peer(peer_info, challenge, signature)

    def encrypt_message(self, message, key, associated_data=b""):
        return self.encryption.encrypt_message(message, key, associated_data)

    def decrypt_message(self, encrypted_message, key, associated_data=b""):
        return self.encryption.decrypt_message(encrypted_message, key, associated_data)

    def check_security(self, ip_address):
        return (
            not self.config.enable_ddos_protection
            or self.ddos_protection.acquire_connection(ip_address)
        )

    def release_connection(self, ip_address):
        self.ddos_protection.release_connection(ip_address)
