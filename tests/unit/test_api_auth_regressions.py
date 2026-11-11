"""Authentication must enforce nonce, token purpose, live sessions and revocation."""

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import jwt
import pytest

from dubchain.api.common.auth import (
    APIKeyAuth,
    AuthError,
    AuthManager,
    JWTAuth,
    SignatureAuth,
    TokenError,
)
from dubchain.crypto.signatures import PrivateKey

SECRET = "test-only-session-secret-" * 2


async def login(manager):
    key = PrivateKey.generate()
    address = key.get_public_key().to_address()
    manager.signature_auth.register_public_key(address, key.get_public_key())
    message = manager.signature_auth.generate_nonce(address)
    signature = key.sign(message.encode()).to_hex()
    return (
        address,
        message,
        signature,
        await manager.authenticate_user(address, signature, message),
    )


@pytest.mark.asyncio
async def test_sessions_require_signature_and_access_purpose_then_logout_revokes_both_tokens():
    manager = AuthManager(SECRET)
    address, message, signature, result = await login(manager)
    assert (await manager.verify_token(result["access_token"]))["user_id"] == address
    assert result["user"]["roles"] == ["readonly"]
    with pytest.raises(TokenError):
        await manager.verify_token(result["refresh_token"])
    with pytest.raises(AuthError):
        await manager.authenticate_user(address, signature, message)
    await manager.logout(address)
    with pytest.raises(TokenError):
        await manager.verify_token(result["access_token"])
    with pytest.raises(TokenError):
        await manager.refresh_access_token(result["refresh_token"])


@pytest.mark.asyncio
async def test_refresh_rotates_and_cannot_resurrect_a_missing_session():
    manager = AuthManager(SECRET)
    _, _, _, result = await login(manager)
    renewed = await manager.refresh_access_token(result["refresh_token"])
    assert await manager.verify_token(renewed["access_token"])
    with pytest.raises(TokenError):
        await manager.refresh_access_token(result["refresh_token"])
    manager.active_sessions.clear()
    with pytest.raises(TokenError):
        await manager.verify_token(renewed["access_token"])


def test_expired_nonce_wrong_identity_and_wrong_key_are_rejected():
    auth = SignatureAuth(max_entries=1)
    key = PrivateKey.generate()
    address = key.get_public_key().to_address()
    auth.register_public_key(address, key.get_public_key())
    with pytest.raises(AuthError):
        auth.register_public_key("not-the-derived-address", key.get_public_key())
    with patch("dubchain.api.common.auth.time.monotonic", return_value=100):
        message = auth.generate_nonce(address)
        with pytest.raises(AuthError):
            auth.generate_nonce(address)
    with patch("dubchain.api.common.auth.time.monotonic", return_value=401):
        assert not auth.verify_signature(
            address, key.sign(message.encode()).to_hex(), message
        )
    message = auth.generate_nonce(address)
    assert not auth.verify_signature(
        address, PrivateKey.generate().sign(message.encode()).to_hex(), message
    )


def test_jwt_rejects_missing_claims_wrong_purpose_and_weak_configuration():
    with pytest.raises(ValueError):
        AuthManager()
    with pytest.raises(ValueError):
        JWTAuth("weak")
    auth = JWTAuth(SECRET)
    token = jwt.encode(
        {"user_id": "alice", "exp": datetime.now(timezone.utc) + timedelta(minutes=1)},
        SECRET,
        algorithm="HS256",
    )
    with pytest.raises(TokenError):
        auth.verify_token(token)
    with pytest.raises(TokenError):
        auth.refresh_token("anything")


def test_api_keys_are_hashed_redacted_copied_bounded_and_revocable():
    auth = APIKeyAuth(max_keys=1)
    token = auth.generate_api_key("alice", ["read"])
    assert token not in repr(auth.api_keys)
    assert token not in repr(auth.list_api_keys("alice"))
    record = auth.verify_api_key(token)
    record["permissions"].append("admin")
    assert auth.verify_api_key(token)["permissions"] == ["read"]
    with pytest.raises(AuthError):
        auth.generate_api_key("alice", ["read"])
    assert auth.revoke_api_key(token)
    assert auth.verify_api_key(token) is None
    with pytest.raises(ValueError):
        auth.generate_api_key("alice", ["read"], datetime.now())


def test_private_key_representations_never_disclose_key_material():
    key = PrivateKey.generate()
    assert key.to_hex() not in repr(key)
    assert key.to_hex()[:8] not in str(key)
    assert "redacted" in repr(key)
