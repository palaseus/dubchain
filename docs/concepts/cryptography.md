# Cryptography and wallets

DubChain uses hashing to identify transactions/blocks, signatures to authorize
spending, and hierarchical derivation for wallets. These primitives do not by
themselves establish the security of a distributed protocol or bridge.

## Sign and verify

```python
from dubchain.crypto.signatures import PrivateKey

private_key = PrivateKey.generate()
public_key = private_key.get_public_key()
message = b"local research example"
signature = private_key.sign(message)
assert public_key.verify(signature, message)
assert not public_key.verify(signature, b"altered")
```

The crypto backend handles signature generation and DER parsing. Application
code should not invent nonce management, aggregate ECDSA signatures with XOR, or
cache authorization solely by a block header. Optimized batches preserve original
signatures and verify each against its public key and message. GPU-facing entry
points use CPU cryptography until independently validated kernels exist.

## Mnemonics and HD derivation

```python
from dubchain.wallet.mnemonic import MnemonicGenerator
from dubchain.wallet.hd_wallet import HDWallet

phrase = MnemonicGenerator().generate()
wallet = HDWallet(phrase, name="Local example")
assert wallet.get_current_account() is not None
```

Keep phrases and private keys secret; do not print or commit them. Mnemonics use
complete BIP39 word lists and checksums. BIP32 fingerprints use HASH160 and hardened
child numbers cover the unsigned 32-bit range. Invalid derivation tweaks and
invalid phrase checksums fail explicitly.

Version 0.3.0 changes transaction framing and therefore signed bytes/hashes.
Earlier versions also generated nonstandard mnemonic phrases. Retain legacy keys
and phrases; neither chain replay nor wallet recovery is automatic. See
[compatibility requirements](../modules/core_wallet.md) before reusing old data.

## Research boundaries

ZKP backends, channel settlement and bridge proofs need independent protocol and
integration validation. Real primitive verification does not remove placeholders
in those systems. See [source](../../src/dubchain/crypto),
[testing scope](../testing/README.md), and [local channels](../state_channels/README.md).
