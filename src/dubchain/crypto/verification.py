"""Shared cryptographic checks for CPU and accelerator entry points."""

import hashlib

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, utils


def hash_bytes(data: bytes, algorithm: str = "sha256") -> bytes:
    """Compute the requested digest; never substitute a different algorithm."""
    if algorithm not in {"sha256", "sha3_256", "blake2b"}:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")
    return hashlib.new(algorithm, data).digest()


def verify_signature_bytes(
    message: bytes, signature: bytes, public_key: bytes, algorithm: str = "secp256k1",
    *, prehashed: bool = False,
) -> bool:
    """Verify raw r||s secp256k1 or raw Ed25519 signatures, failing closed."""
    try:
        if algorithm in {"secp256k1", "ecdsa"}:
            if len(signature) != 64:
                return False
            key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), public_key)
            der = utils.encode_dss_signature(
                int.from_bytes(signature[:32], "big"),
                int.from_bytes(signature[32:], "big"),
            )
            digest = utils.Prehashed(hashes.SHA256()) if prehashed else hashes.SHA256()
            key.verify(der, message, ec.ECDSA(digest))
        elif algorithm == "ed25519" and not prehashed:
            ed25519.Ed25519PublicKey.from_public_bytes(public_key).verify(signature, message)
        else:
            return False
        return True
    except (InvalidSignature, ValueError, TypeError, OverflowError):
        return False


def verify_batch(verifications):
    results = []
    for verification in verifications:
        try:
            message, signature, public_key, algorithm = verification
            results.append(verify_signature_bytes(message, signature, public_key, algorithm))
        except (TypeError, ValueError):
            results.append(False)
    return results
