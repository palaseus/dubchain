"""End-to-end regression tests for consensus and wallet validation boundaries."""

from dataclasses import replace
from unittest.mock import patch

import pytest
from mnemonic import Mnemonic

from dubchain.core.block import Block
from dubchain.core.block_validator import BlockValidator
from dubchain.core.blockchain import Blockchain
from dubchain.core.consensus import ConsensusConfig
from dubchain.core.transaction import Transaction, TransactionInput, TransactionOutput
from dubchain.crypto.hashing import Hash
from dubchain.crypto.signatures import PrivateKey
from dubchain.errors.exceptions import ValidationError
from dubchain.wallet.hd_wallet import HDWallet, WalletError
from dubchain.wallet.key_derivation import HDKeyDerivation, ExtendedKey
from dubchain.wallet.mnemonic import (
    Language,
    MnemonicConfig,
    MnemonicGenerator,
    MnemonicValidator,
)
from dubchain.wallet.multisig_wallet import MultisigSignature


@pytest.fixture
def funded_chain():
    key = PrivateKey.generate()
    chain = Blockchain(ConsensusConfig(min_difficulty=0, max_difficulty=0))
    chain.create_genesis_block(key.get_public_key().to_address(), 1000)
    return chain, key


def spend(chain, key, amount=600, recipient="recipient"):
    return Transaction.create_transfer(
        key, recipient, amount, list(chain.state.utxos.values()), fee=10
    )


def candidate(chain, transactions, reward=50 * 10**8):
    height = chain.state.block_height + 1
    return Block.create_block(
        [Transaction.create_coinbase("miner", reward, height), *transactions],
        chain.state.blocks[-1],
        difficulty=0,
    )


def test_duplicate_inputs_cannot_inflate_balance(funded_chain):
    chain, key = funded_chain
    utxo = next(iter(chain.state.utxos.values()))
    tx_input = TransactionInput(utxo.tx_hash, utxo.output_index)
    tx = Transaction([tx_input, tx_input], [TransactionOutput(1500, "attacker")])
    tx = tx.sign_input(0, key).sign_input(1, key)
    assert not tx.is_valid(chain.state.utxos)
    assert not chain.add_transaction(tx)


def test_block_double_spend_is_rejected_without_mutation(funded_chain):
    chain, key = funded_chain
    first = spend(chain, key)
    second = spend(chain, key, recipient="second")
    block = candidate(chain, [first, second])
    before = chain.export_state()
    assert not block.is_valid(chain.state.utxos, chain.state.blocks[-1])
    assert not chain.add_block(block)
    assert chain.export_state() == before
    assert (
        not BlockValidator()
        .validate_block(block, chain.state.blocks[-1], chain.state.utxos)
        .is_valid
    )


def test_dependent_spends_are_applied_in_order(funded_chain):
    chain, key = funded_chain
    receiver = PrivateKey.generate()
    first = spend(chain, key, recipient=receiver.get_public_key().to_address())
    second = Transaction.create_transfer(
        receiver, "final", 500, first.get_utxos_created(), fee=10
    )
    block = candidate(chain, [first, second], reward=50 * 10**8 + 20)
    assert chain.add_block(block)
    assert second.get_utxos_consumed()[0] not in chain.state.utxos
    assert chain.get_balance("final") == 500
    assert chain.get_balance(receiver.get_public_key().to_address()) == 90
    assert chain.validate_chain()


@pytest.mark.parametrize(
    "mutation", ["parent", "height", "difficulty", "gas", "reward", "coinbase"]
)
def test_invalid_consensus_fields_rejected(funded_chain, mutation):
    chain, _ = funded_chain
    block = candidate(chain, [])
    if mutation == "parent":
        block = replace(block, header=replace(block.header, previous_hash=Hash.zero()))
    elif mutation == "height":
        block = replace(block, header=replace(block.header, block_height=9))
    elif mutation == "difficulty":
        header = replace(block.header, difficulty=1)
        header = chain.consensus_engine.proof_of_work.mine_block(header)
        block = replace(block, header=header)
    elif mutation == "gas":
        block = replace(block, header=replace(block.header, gas_used=0))
    elif mutation == "reward":
        block = candidate(chain, [], reward=50 * 10**8 + 1)
    else:
        block = candidate(chain, [Transaction.create_coinbase("attacker", 1, 1)])
    assert not chain.add_block(block)
    assert len(chain.state.blocks) == 1


def test_mempool_rejects_coinbase_conflicts_and_fake_transactions(funded_chain):
    chain, key = funded_chain
    assert chain.add_transaction(spend(chain, key))
    assert not chain.add_transaction(spend(chain, key, recipient="other"))
    assert not chain.add_transaction(Transaction.create_coinbase("attacker", 100, 1))
    with pytest.raises(ValidationError):
        chain.process_transaction(type("Fake", (), {"transaction_id": "fake"})())


def test_process_transaction_validates_real_signed_transaction(funded_chain):
    chain, key = funded_chain
    assert chain.process_transaction(spend(chain, key))
    assert chain.mine_block("miner") is not None
    assert chain.get_balance("recipient") == 600
    assert chain.get_balance("miner") == 50 * 10**8 + 10
    assert chain.validate_chain()


def test_conflicting_pending_spend_removed_after_external_block(funded_chain):
    chain, key = funded_chain
    assert chain.add_transaction(spend(chain, key))
    assert chain.add_block(candidate(chain, [spend(chain, key, recipient="other")]))
    assert not chain.get_pending_transactions()


def test_failed_state_update_does_not_append_block(funded_chain):
    chain, _ = funded_chain
    before = chain.export_state()
    with patch.object(
        chain, "_utxos_after_block", side_effect=ValueError("cannot apply")
    ):
        assert not chain.add_block(candidate(chain, []))
    assert chain.export_state() == before


def test_genesis_initialization_populates_chain_and_utxos():
    genesis = Block.create_genesis_block("owner", 123, difficulty=0)
    chain = Blockchain()
    chain.initialize_genesis(genesis)
    assert chain.state.blocks == [genesis]
    assert chain.genesis_block == genesis
    assert chain.get_balance("owner") == 123
    with pytest.raises(ValueError):
        chain.initialize_genesis(genesis)


def test_halving_uses_next_block_height():
    chain = Blockchain()
    chain.state.block_height = 209999
    assert chain._calculate_block_reward() == 25 * 10**8


def test_block_validation_cache_cannot_bypass_utxo_checks(funded_chain):
    chain, key = funded_chain
    block = candidate(chain, [spend(chain, key)])
    validator = BlockValidator()
    parent = chain.state.blocks[-1]
    assert validator.validate_block(block, parent, chain.state.utxos).is_valid
    assert not validator.validate_block(block, parent, {}).is_valid


def test_block_validation_cache_cannot_bypass_body_checks(funded_chain):
    chain, key = funded_chain
    block = candidate(chain, [spend(chain, key)])
    validator = BlockValidator()
    parent = chain.state.blocks[-1]
    assert validator.validate_block(block, parent, chain.state.utxos).is_valid
    block.transactions.pop()
    assert not validator.validate_block(block, parent, chain.state.utxos).is_valid


@pytest.mark.parametrize("amount,fee", [(0, 0), (-1, 0), (1, -1)])
def test_transfer_rejects_invalid_amounts(funded_chain, amount, fee):
    chain, key = funded_chain
    with pytest.raises(ValueError):
        Transaction.create_transfer(
            key, "recipient", amount, list(chain.state.utxos.values()), fee
        )


@pytest.mark.parametrize("bits", [128, 160, 192, 224, 256])
@pytest.mark.parametrize("language", list(Language))
def test_bip39_matches_reference_and_validates_all_lengths(bits, language):
    config = MnemonicConfig(
        entropy_bits=bits, word_count=bits * 33 // 352, language=language
    )
    entropy = bytes(range(bits // 8))
    phrase = MnemonicGenerator(config).generate(entropy)
    expected = Mnemonic(language.value).to_mnemonic(entropy)
    assert phrase.split() == expected.split()
    assert MnemonicValidator(MnemonicConfig(language=language)).validate(phrase)


def test_bip39_known_vector_and_invalid_checksum():
    phrase = "abandon " * 11 + "about"
    config = MnemonicConfig(entropy_bits=128, word_count=12)
    assert MnemonicGenerator(config).generate(bytes(16)) == phrase
    assert MnemonicValidator().validate(phrase)
    assert not MnemonicValidator().validate("abandon " * 12)
    with pytest.raises(WalletError):
        HDWallet("abandon " * 12)


def test_custom_wordlist_round_trip():
    config = MnemonicConfig(custom_wordlist=[f"word{i}" for i in range(2048)])
    phrase = MnemonicGenerator(config).generate(bytes(range(32)))
    assert MnemonicValidator(config).validate(phrase)
    assert all(word.startswith("word") for word in phrase.split())


def test_bip32_first_hardened_child_known_vector():
    derivation = HDKeyDerivation(bytes.fromhex("000102030405060708090a0b0c0d0e0f"))
    assert (
        derivation.master_key.hex()
        == "e8f32e723decf4051aefac8e2c93c9c5b214313817cdb01a1494b917c8436b35"
    )
    child, chain_code = derivation._derive_child_key(
        derivation.master_key, derivation.master_chain_code, 0x80000000
    )
    assert (
        child.hex()
        == "edb2e14f9ee77d26dd93b4ecede8d16ed408ce149b6cd80b0715a2d911a0afea"
    )
    assert (
        chain_code.hex()
        == "47fdacbd0f1097043b78c63c20c34ef4ed9a111d980047ad16282c7ae6236141"
    )
    master = ExtendedKey(
        derivation.master_key, derivation.master_chain_code, 0, bytes(4), 0
    )
    assert master.fingerprint().hex() == "3442193e"


def test_multisig_serialization_preserves_message_and_signature():
    key = PrivateKey.generate()
    original = MultisigSignature("participant", key.sign(b"transaction"))
    restored = MultisigSignature.from_dict(original.to_dict())
    assert restored.signature == original.signature
    assert key.get_public_key().verify(restored.signature, b"transaction")


def test_transaction_hash_commits_to_optional_field_positions():
    base = Transaction.create_coinbase("recipient", 1, 0)
    assert (
        replace(base, data=b"payload", contract_code=None).get_hash()
        != replace(base, data=None, contract_code=b"payload").get_hash()
    )
    assert replace(base, data=b"").get_hash() != replace(base, data=None).get_hash()
    outputs = [
        TransactionOutput(1, "recipient", script_pubkey=b"payload"),
        TransactionOutput(1, "recipient", data=b"payload"),
        TransactionOutput(1, "recipient", contract_address="payload"),
    ]
    assert len({replace(base, outputs=[output]).get_hash() for output in outputs}) == 3


def test_output_address_length_counts_utf8_bytes():
    output = TransactionOutput(1, "受取人")
    assert int.from_bytes(output.to_bytes()[8:12], "big") == len("受取人".encode())


@pytest.mark.parametrize("limit", ["gas", "size", "count"])
def test_mining_keeps_excess_transactions_pending(funded_chain, limit):
    chain, key = funded_chain
    tx = spend(chain, key)
    assert chain.add_transaction(tx)
    if limit == "gas":
        chain.config.max_gas_per_block = 21000
    elif limit == "size":
        template = candidate(chain, [])
        chain.config.max_block_size = len(template.to_bytes())
    else:
        chain.config.max_transactions_per_block = 1
    mined = chain.mine_block("miner")
    assert mined is not None
    assert len(mined.transactions) == 1
    assert chain.get_pending_transactions() == [tx]


def test_mining_respects_configured_minimum_interval(funded_chain):
    chain, _ = funded_chain
    chain.config.min_block_interval = 5
    previous_time = chain.state.blocks[-1].header.timestamp
    mined = chain.mine_block("miner")
    assert mined is not None
    assert mined.header.timestamp >= previous_time + 5
