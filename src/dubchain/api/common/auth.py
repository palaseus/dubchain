"""Explicitly configured authentication primitives with bounded local sessions.

Session/nonce state is process-local. Use a single worker, or supply a separately
validated shared session service before distributing authentication across workers.
"""

from copy import deepcopy
import hashlib
import json
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

import jwt

from ...crypto.signatures import PublicKey, Signature


class AuthError(Exception):
    pass


class TokenError(AuthError):
    pass


class SignatureError(AuthError):
    pass


class JWTAuth:
    def __init__(self, secret_key, algorithm="HS256"):
        if not isinstance(secret_key, str) or len(secret_key.encode()) < 32:
            raise ValueError(
                "An explicit high-entropy JWT secret of at least 32 bytes is required"
            )
        if algorithm not in {"HS256", "HS384", "HS512"}:
            raise ValueError("Unsupported JWT signing algorithm")
        self.secret_key, self.algorithm = secret_key, algorithm
        self.token_expiry, self.refresh_expiry = timedelta(hours=24), timedelta(days=7)

    def _create(self, user_data, kind, expiry):
        user_id, session_id = user_data.get("user_id"), user_data.get("session_id")
        if (
            not isinstance(user_id, str)
            or not user_id
            or not isinstance(session_id, str)
            or not session_id
        ):
            raise TokenError("User and session identity required")
        now = datetime.now(timezone.utc)
        payload = {
            "user_id": user_id,
            "sid": session_id,
            "address": user_data.get("address"),
            "roles": list(user_data.get("roles", [])),
            "permissions": list(user_data.get("permissions", [])),
            "type": kind,
            "iss": "dubchain",
            "aud": "dubchain-api",
            "iat": now,
            "exp": now + expiry,
            "jti": secrets.token_urlsafe(32),
        }
        return jwt.encode(payload, self.secret_key, algorithm=self.algorithm)

    def create_token(self, user_data):
        return self._create(user_data, "access", self.token_expiry)

    def create_refresh_token(self, user_id, session_id=None):
        return self._create(
            {"user_id": user_id, "session_id": session_id},
            "refresh",
            self.refresh_expiry,
        )

    def verify_token(self, token, token_type="access"):
        if not isinstance(token, str) or len(token) > 16384:
            raise TokenError("Invalid token")
        try:
            payload = jwt.decode(
                token,
                self.secret_key,
                algorithms=[self.algorithm],
                issuer="dubchain",
                audience="dubchain-api",
                options={
                    "require": [
                        "exp",
                        "iat",
                        "jti",
                        "iss",
                        "aud",
                        "user_id",
                        "sid",
                        "type",
                    ]
                },
            )
            if (
                payload["type"] != token_type
                or not isinstance(payload["sid"], str)
                or not isinstance(payload["user_id"], str)
            ):
                raise TokenError("Token purpose or identity mismatch")
            return payload
        except jwt.InvalidTokenError as error:
            raise TokenError("Invalid or expired token") from error

    def refresh_token(self, refresh_token):
        raise TokenError("Refresh requires session validation through AuthManager")


class SignatureAuth:
    def __init__(self, max_entries=10000):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("Invalid nonce capacity")
        self.nonce_cache, self.public_keys = {}, {}
        self.nonce_ttl, self.max_entries = 300, max_entries
        self._lock = threading.RLock()

    def register_public_key(self, address, public_key):
        key = PublicKey.from_hex(
            public_key if isinstance(public_key, str) else public_key.to_hex()
        )
        if key.to_address() != address:
            raise SignatureError("Public key does not match address")
        with self._lock:
            if (
                address not in self.public_keys
                and len(self.public_keys) >= self.max_entries
            ):
                raise SignatureError("Public key capacity exhausted")
            self.public_keys[address] = key

    def generate_nonce(self, address):
        if not isinstance(address, str) or not 0 < len(address.encode()) <= 256:
            raise SignatureError("Invalid address")
        with self._lock:
            self.cleanup_expired_nonces()
            if len(self.nonce_cache) >= self.max_entries:
                raise SignatureError("Nonce capacity exhausted")
            message = json.dumps(
                {
                    "domain": "dubchain-api-auth-v1",
                    "address": address,
                    "nonce": secrets.token_urlsafe(32),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            self.nonce_cache[message] = {
                "address": address,
                "timestamp": time.monotonic(),
            }
            return message

    def verify_signature(self, address, signature, message):
        if (
            not isinstance(message, str)
            or len(message) > 2048
            or not isinstance(signature, str)
            or len(signature) != 128
        ):
            return False
        with self._lock:
            self.cleanup_expired_nonces()
            nonce = self.nonce_cache.pop(message, None)
            if nonce is None or nonce["address"] != address:
                return False
            key = self.public_keys.get(address)
            if key is None:
                return False
            try:
                return key.verify(
                    Signature.from_hex(signature, message.encode()), message.encode()
                )
            except (ValueError, TypeError, AttributeError):
                return False

    def _get_public_key_from_address(self, address):
        return self.public_keys.get(address)

    def cleanup_expired_nonces(self):
        with self._lock:
            now = time.monotonic()
            for nonce, data in list(self.nonce_cache.items()):
                if now - data["timestamp"] >= self.nonce_ttl:
                    del self.nonce_cache[nonce]


class RoleBasedAuth:
    """Role-based access control."""

    def __init__(self):
        """Initialize RBAC."""
        self.roles = {
            "admin": {
                "permissions": ["*"],  # All permissions
                "description": "Administrator with full access",
            },
            "validator": {
                "permissions": [
                    "consensus.participate",
                    "consensus.propose",
                    "consensus.vote",
                    "network.peer",
                    "metrics.read",
                ],
                "description": "Validator with consensus participation rights",
            },
            "governor": {
                "permissions": [
                    "governance.propose",
                    "governance.vote",
                    "governance.execute",
                    "metrics.read",
                ],
                "description": "Governance participant",
            },
            "user": {
                "permissions": [
                    "wallet.create",
                    "wallet.read",
                    "transaction.create",
                    "contract.deploy",
                    "contract.call",
                    "bridge.transfer",
                    "metrics.read",
                ],
                "description": "Regular user with basic blockchain access",
            },
            "readonly": {
                "permissions": [
                    "blockchain.read",
                    "transaction.read",
                    "contract.read",
                    "metrics.read",
                ],
                "description": "Read-only access",
            },
        }

    def has_permission(self, user_roles: list[str], required_permission: str) -> bool:
        """Check if user has required permission."""
        for role in user_roles:
            if role in self.roles:
                permissions = self.roles[role]["permissions"]
                if "*" in permissions or required_permission in permissions:
                    return True
        return False

    def get_user_permissions(self, user_roles: list[str]) -> list[str]:
        """Get all permissions for user roles."""
        permissions = set()
        for role in user_roles:
            if role in self.roles:
                permissions.update(self.roles[role]["permissions"])
        return list(permissions)

    def add_role(self, role_name: str, permissions: list[str], description: str = ""):
        """Add custom role."""
        self.roles[role_name] = {"permissions": permissions, "description": description}

    def remove_role(self, role_name: str):
        """Remove role."""
        if role_name in self.roles:
            del self.roles[role_name]


class AuthManager:
    def __init__(self, secret_key=None, max_sessions=10000):
        if type(max_sessions) is not int or max_sessions < 1:
            raise ValueError("Invalid session capacity")
        self.jwt_auth = JWTAuth(secret_key)
        self.signature_auth = SignatureAuth()
        self.rbac = RoleBasedAuth()
        self.active_sessions = {}
        self.session_ttl, self.max_sessions = 3600, max_sessions
        self._lock = threading.RLock()

    def _tokens(self, user, session_id):
        data = {**user, "session_id": session_id}
        access = self.jwt_auth.create_token(data)
        refresh = self.jwt_auth.create_refresh_token(user["user_id"], session_id)
        self.active_sessions[session_id]["refresh_jti"] = self.jwt_auth.verify_token(
            refresh, "refresh"
        )["jti"]
        return {
            "access_token": access,
            "refresh_token": refresh,
            "session_id": session_id,
            "user": deepcopy(user),
            "expires_in": int(self.jwt_auth.token_expiry.total_seconds()),
        }

    async def authenticate_user(self, address, signature, message):
        if not self.signature_auth.verify_signature(address, signature, message):
            raise AuthError("Invalid or replayed signature")
        user = await self._get_user_data(address)
        with self._lock:
            self.cleanup_expired_sessions()
            if len(self.active_sessions) >= self.max_sessions:
                raise AuthError("Session capacity exhausted")
            session_id = secrets.token_urlsafe(32)
            self.active_sessions[session_id] = {
                "user_data": deepcopy(user),
                "created_at": time.monotonic(),
                "last_activity": time.monotonic(),
            }
            return self._tokens(user, session_id)

    def _session(self, payload):
        self.cleanup_expired_sessions()
        session = self.active_sessions.get(payload["sid"])
        if session is None or session["user_data"]["user_id"] != payload["user_id"]:
            raise TokenError("Session is missing or revoked")
        session["last_activity"] = time.monotonic()
        return session

    async def verify_token(self, token):
        payload = self.jwt_auth.verify_token(token)
        with self._lock:
            self._session(payload)
        return payload

    async def refresh_access_token(self, refresh_token):
        payload = self.jwt_auth.verify_token(refresh_token, "refresh")
        with self._lock:
            session = self._session(payload)
            if session["refresh_jti"] != payload["jti"]:
                raise TokenError("Refresh token already rotated")
            return self._tokens(session["user_data"], payload["sid"])

    async def logout(self, user_id):
        with self._lock:
            for session_id, session in list(self.active_sessions.items()):
                if session["user_data"]["user_id"] == user_id:
                    del self.active_sessions[session_id]

    def has_permission(self, user_roles, permission):
        return self.rbac.has_permission(user_roles, permission)

    def get_user_permissions(self, user_roles):
        return self.rbac.get_user_permissions(user_roles)

    async def _get_user_data(self, address):
        return {
            "user_id": address,
            "address": address,
            "roles": ["readonly"],
            "permissions": self.rbac.get_user_permissions(["readonly"]),
        }

    def cleanup_expired_sessions(self):
        with self._lock:
            now = time.monotonic()
            for session_id, session in list(self.active_sessions.items()):
                if now - session["last_activity"] >= self.session_ttl:
                    del self.active_sessions[session_id]

    def get_session_stats(self):
        with self._lock:
            self.cleanup_expired_sessions()
            return {
                "active_sessions": len(self.active_sessions),
                "session_ttl": self.session_ttl,
                "roles_defined": len(self.rbac.roles),
                "permissions_defined": sum(
                    len(role["permissions"]) for role in self.rbac.roles.values()
                ),
            }


class APIKeyAuth:
    def __init__(self, max_keys=10000):
        if type(max_keys) is not int or max_keys < 1:
            raise ValueError("Invalid API key capacity")
        self.api_keys, self.max_keys = {}, max_keys
        self.key_prefix = "dub_"
        self._lock = threading.RLock()

    @staticmethod
    def _digest(value):
        return hashlib.sha256(value.encode()).hexdigest()

    def generate_api_key(self, user_id, permissions, expires_at=None):
        if expires_at is not None and (
            expires_at.tzinfo is None or expires_at <= datetime.now(timezone.utc)
        ):
            raise ValueError("Expiration must be a future timezone-aware datetime")
        with self._lock:
            now = datetime.now(timezone.utc)
            self.api_keys = {
                key: record
                for key, record in self.api_keys.items()
                if record["expires_at"] is None or record["expires_at"] > now
            }
            if len(self.api_keys) >= self.max_keys:
                raise AuthError("API key capacity exhausted")
            secret = self.key_prefix + secrets.token_urlsafe(32)
            digest = self._digest(secret)
            self.api_keys[digest] = {
                "key_id": digest[:16],
                "user_id": user_id,
                "permissions": list(permissions),
                "created_at": now,
                "expires_at": expires_at,
                "last_used": None,
                "usage_count": 0,
            }
            return secret

    def verify_api_key(self, api_key):
        if not isinstance(api_key, str) or len(api_key) > 256:
            return None
        with self._lock:
            digest = self._digest(api_key)
            data = self.api_keys.get(digest)
            if data is None:
                return None
            now = datetime.now(timezone.utc)
            if data["expires_at"] is not None and data["expires_at"] <= now:
                del self.api_keys[digest]
                return None
            data["last_used"], data["usage_count"] = now, data["usage_count"] + 1
            return deepcopy(data)

    def revoke_api_key(self, api_key):
        with self._lock:
            return self.api_keys.pop(self._digest(api_key), None) is not None

    def list_api_keys(self, user_id):
        with self._lock:
            return [
                deepcopy(data)
                for data in self.api_keys.values()
                if data["user_id"] == user_id
            ]
