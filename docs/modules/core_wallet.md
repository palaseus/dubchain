# Core, cryptography and wallet compatibility

## Core validation

The local core is UTXO-based proof of work. Transaction validation checks integer
transfer values, signatures, duplicate inputs, available outputs and mempool
conflicts. Block validation checks ordered spends, duplicate coinbases, parent
links, height, expected difficulty, fees/rewards and gas. Mining respects block
size, gas, transaction-count and minimum-interval limits. Genesis initialization
populates chain and UTXO state; chain validation replays transactions rather than
trusting header-only cached validation.

Use the [quick start](../quickstart/README.md) and
[basic demo](../../examples/basic_blockchain_demo.py). Research PoS/DPoS/PBFT and
hybrid consensus modules are separate from this core.

## Transaction compatibility

0.3.0 frames optional fields and UTF-8 addresses unambiguously. This changes bytes
committed by transaction signatures and hashes. Existing chain data needs an
explicit migration/replay plan or a new research network; automatic conversion is
not provided. Never assume a previously signed transaction retains its identity.

## Wallet compatibility

Mnemonic generation uses complete BIP39 word lists, correct checksum bit packing,
all supported entropy sizes and custom-word-list validation. Wallet construction
validates checksums. BIP32 fingerprints use HASH160, hardened child numbers retain
the full unsigned 32-bit range, and invalid derivation tweaks fail explicitly.

Earlier truncated/repeated word lists produced nonstandard phrases. Retain old
keys and phrases and review recovery separately. Regenerating a wallet or replacing
an invalid phrase is not a safe migration strategy. Do not print or commit wallet
secrets when experimenting with examples.

## Cryptographic execution

Optimized and hardware-facing signature entry points perform actual ECDSA or
Ed25519 verification with public keys; unsupported algorithms fail explicitly.
Optimized signing returns raw 64-byte signatures matching verification. Batch
verification preserves order and works when called inside an active event loop.
ECDSA batch results retain original signatures; they do not claim a compact
cryptographic aggregate. Optimized key generation returns matching keys and DER
encoding/decoding delegates to the cryptography library.

Accelerator paths currently use CPU cryptography until GPU kernels are independently
validated. CPU fallback batching retains every input. These fixes do not establish
production readiness of ZKP backends or unimplemented protocol integrations.

## Verification

```bash
python scripts/check_core.py
python -m pytest tests/unit/test_wallet*.py tests/unit/test_crypto*.py --timeout=30
```

See [testing](../testing/README.md), [core source](../../src/dubchain/core),
[wallet source](../../src/dubchain/wallet) and [crypto source](../../src/dubchain/crypto).
