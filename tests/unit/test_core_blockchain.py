"""Tests for core blockchain module."""

import time
from unittest.mock import MagicMock, Mock, patch

import pytest

from dubchain.core.block import Block
from dubchain.core.blockchain import Blockchain, BlockchainState
from dubchain.core.consensus import ConsensusConfig, ConsensusEngine
from dubchain.core.transaction import UTXO, Transaction, TransactionType
from dubchain.crypto.hashing import Hash
from dubchain.crypto.signatures import PrivateKey
from dataclasses import replace
from dubchain.errors.exceptions import ValidationError


def _fund(chain):
    key = PrivateKey.generate()
    chain.config.min_difficulty = 0
    chain.config.max_difficulty = 0
    chain.create_genesis_block(key.get_public_key().to_address(), 1000)
    return key


def _next_block(chain, transactions=()):
    height = chain.state.block_height + 1
    coinbase = Transaction.create_coinbase("miner", 50 * 10**8, height)
    return Block.create_block(
        [coinbase, *transactions], chain.state.blocks[-1], difficulty=0
    )


class TestBlockchainState:
    """Test BlockchainState functionality."""

    @pytest.fixture
    def blockchain_state(self):
        """Fixture for blockchain state."""
        return BlockchainState()

    def test_blockchain_state_creation(self):
        """Test creating blockchain state."""
        state = BlockchainState()

        assert isinstance(state.blocks, list)
        assert isinstance(state.utxos, dict)
        assert isinstance(state.pending_transactions, list)
        assert state.block_height == 0
        assert state.total_difficulty == 0
        assert state.last_block_time == 0

    def test_get_balance(self, blockchain_state):
        """Test getting balance for address."""
        # Add some UTXOs
        utxo1 = Mock(spec=UTXO)
        utxo1.recipient_address = "address1"
        utxo1.amount = 100
        utxo1.get_key.return_value = "utxo1"

        utxo2 = Mock(spec=UTXO)
        utxo2.recipient_address = "address1"
        utxo2.amount = 50
        utxo2.get_key.return_value = "utxo2"

        utxo3 = Mock(spec=UTXO)
        utxo3.recipient_address = "address2"
        utxo3.amount = 200
        utxo3.get_key.return_value = "utxo3"

        blockchain_state.utxos["utxo1"] = utxo1
        blockchain_state.utxos["utxo2"] = utxo2
        blockchain_state.utxos["utxo3"] = utxo3

        balance1 = blockchain_state.get_balance("address1")
        balance2 = blockchain_state.get_balance("address2")
        balance3 = blockchain_state.get_balance("address3")

        assert balance1 == 150
        assert balance2 == 200
        assert balance3 == 0

    def test_get_utxos_for_address(self, blockchain_state):
        """Test getting UTXOs for address."""
        # Add some UTXOs
        utxo1 = Mock(spec=UTXO)
        utxo1.recipient_address = "address1"
        utxo1.get_key.return_value = "utxo1"

        utxo2 = Mock(spec=UTXO)
        utxo2.recipient_address = "address1"
        utxo2.get_key.return_value = "utxo2"

        utxo3 = Mock(spec=UTXO)
        utxo3.recipient_address = "address2"
        utxo3.get_key.return_value = "utxo3"

        blockchain_state.utxos["utxo1"] = utxo1
        blockchain_state.utxos["utxo2"] = utxo2
        blockchain_state.utxos["utxo3"] = utxo3

        utxos1 = blockchain_state.get_utxos_for_address("address1")
        utxos2 = blockchain_state.get_utxos_for_address("address2")
        utxos3 = blockchain_state.get_utxos_for_address("address3")

        assert len(utxos1) == 2
        assert utxo1 in utxos1
        assert utxo2 in utxos1
        assert len(utxos2) == 1
        assert utxo3 in utxos2
        assert len(utxos3) == 0

    def test_add_utxo(self, blockchain_state):
        """Test adding UTXO."""
        utxo = Mock(spec=UTXO)
        utxo.get_key.return_value = "utxo_key"

        blockchain_state.add_utxo(utxo)

        assert "utxo_key" in blockchain_state.utxos
        assert blockchain_state.utxos["utxo_key"] == utxo

    def test_remove_utxo(self, blockchain_state):
        """Test removing UTXO."""
        utxo = Mock(spec=UTXO)
        utxo.get_key.return_value = "utxo_key"

        blockchain_state.utxos["utxo_key"] = utxo
        assert "utxo_key" in blockchain_state.utxos

        blockchain_state.remove_utxo("utxo_key")
        assert "utxo_key" not in blockchain_state.utxos

    def test_add_pending_transaction(self, blockchain_state):
        """Test adding pending transaction."""
        transaction = Mock(spec=Transaction)

        blockchain_state.add_pending_transaction(transaction)

        assert transaction in blockchain_state.pending_transactions

    def test_remove_pending_transaction(self, blockchain_state):
        """Test removing pending transaction."""
        transaction = Mock(spec=Transaction)

        blockchain_state.pending_transactions.append(transaction)
        assert transaction in blockchain_state.pending_transactions

        blockchain_state.remove_pending_transaction(transaction)
        assert transaction not in blockchain_state.pending_transactions

    def test_update_state(self, blockchain_state):
        """Test updating state."""
        block = Mock(spec=Block)
        block.header = Mock()
        block.header.block_height = 5
        block.header.timestamp = 1234567890
        block.header.difficulty = 100

        blockchain_state.update_state(block)

        assert blockchain_state.block_height == 5
        assert blockchain_state.last_block_time == 1234567890
        assert blockchain_state.total_difficulty == 100


class TestBlockchain:
    """Test Blockchain functionality."""

    @pytest.fixture
    def blockchain(self):
        """Fixture for blockchain."""
        return Blockchain()

    def test_blockchain_creation(self):
        """Test creating blockchain."""
        chain = Blockchain()

        assert isinstance(chain.state, BlockchainState)
        assert isinstance(chain.consensus_engine, ConsensusEngine)
        assert chain.genesis_block is None

    def test_initialize_genesis(self, blockchain):
        genesis = Block.create_genesis_block("owner", 1000, difficulty=0)
        blockchain.initialize_genesis(genesis)
        assert blockchain.genesis_block == genesis
        assert blockchain.state.blocks == [genesis]
        assert blockchain.get_balance("owner") == 1000

    def test_add_block(self, blockchain):
        _fund(blockchain)
        block = _next_block(blockchain)
        assert blockchain.add_block(block)
        assert blockchain.state.blocks[-1] == block
        assert blockchain.state.block_height == 1

    def test_add_invalid_block(self, blockchain):
        _fund(blockchain)
        block = _next_block(blockchain)
        invalid = replace(
            block, header=replace(block.header, previous_hash=Hash.zero())
        )
        assert not blockchain.add_block(invalid)
        assert len(blockchain.state.blocks) == 1

    def test_validate_block(self, blockchain):
        _fund(blockchain)
        assert blockchain._validate_block(_next_block(blockchain))

    def test_validate_block_invalid(self, blockchain):
        _fund(blockchain)
        block = _next_block(blockchain)
        invalid = replace(block, header=replace(block.header, block_height=9))
        assert not blockchain._validate_block(invalid)

    def test_process_transaction(self, blockchain):
        key = _fund(blockchain)
        transaction = blockchain.create_transfer_transaction(
            key, "receiver", 600, fee=10
        )
        assert transaction is not None
        assert blockchain.process_transaction(transaction)
        assert blockchain.get_pending_transactions() == [transaction]

    def test_process_invalid_transaction(self, blockchain):
        """Test processing invalid transaction."""
        transaction = Mock(spec=Transaction)
        transaction.transaction_id = "tx1"
        transaction.transaction_type = TransactionType.REGULAR

        # Mock validation failure
        with patch.object(blockchain, "validate_transaction", return_value=False):
            with pytest.raises(ValidationError):
                blockchain.process_transaction(transaction)

    def test_validate_transaction(self, blockchain):
        """Test validating transaction."""
        transaction = Mock(spec=Transaction)
        transaction.transaction_id = "tx1"
        transaction.transaction_type = TransactionType.REGULAR

        # Mock transaction validation
        with patch.object(transaction, "is_valid", return_value=True):
            result = blockchain.validate_transaction(transaction)

        assert result is True

    def test_get_block_by_hash(self, blockchain):
        _fund(blockchain)
        genesis = blockchain.genesis_block
        block = blockchain.mine_block("miner")
        assert block is not None
        assert blockchain.get_block_by_hash(genesis.get_hash()) == genesis
        assert blockchain.get_block_by_hash(block.get_hash()) == block
        assert blockchain.get_block_by_hash(Hash.zero()) is None

    def test_get_block_by_height(self, blockchain):
        _fund(blockchain)
        block = blockchain.mine_block("miner")
        assert block is not None
        assert blockchain.get_block_by_height(0) == blockchain.genesis_block
        assert blockchain.get_block_by_height(1) == block
        assert blockchain.get_block_by_height(2) is None
        assert blockchain.get_block_by_height(-1) is None

    def test_get_balance(self, blockchain):
        """Test getting balance."""
        # Add some UTXOs to state
        utxo1 = Mock(spec=UTXO)
        utxo1.recipient_address = "address1"
        utxo1.amount = 100
        utxo1.get_key.return_value = "utxo1"

        utxo2 = Mock(spec=UTXO)
        utxo2.recipient_address = "address1"
        utxo2.amount = 50
        utxo2.get_key.return_value = "utxo2"

        blockchain.state.utxos["utxo1"] = utxo1
        blockchain.state.utxos["utxo2"] = utxo2

        balance = blockchain.get_balance("address1")
        assert balance == 150

    def test_get_utxos_for_address(self, blockchain):
        """Test getting UTXOs for address."""
        # Add some UTXOs to state
        utxo1 = Mock(spec=UTXO)
        utxo1.recipient_address = "address1"
        utxo1.get_key.return_value = "utxo1"

        utxo2 = Mock(spec=UTXO)
        utxo2.recipient_address = "address1"
        utxo2.get_key.return_value = "utxo2"

        blockchain.state.utxos["utxo1"] = utxo1
        blockchain.state.utxos["utxo2"] = utxo2

        utxos = blockchain.get_utxos_for_address("address1")
        assert len(utxos) == 2
        assert utxo1 in utxos
        assert utxo2 in utxos

    def test_validate_chain(self, blockchain):
        key = _fund(blockchain)
        transaction = blockchain.create_transfer_transaction(
            key, "receiver", 600, fee=10
        )
        assert blockchain.add_transaction(transaction)
        assert blockchain.mine_block("miner") is not None
        assert blockchain.validate_chain()

    def test_validate_chain_invalid(self, blockchain):
        _fund(blockchain)
        block = _next_block(blockchain)
        blockchain.state.blocks.append(
            replace(block, header=replace(block.header, previous_hash=Hash.zero()))
        )
        assert not blockchain.validate_chain()

    def test_get_chain_info(self, blockchain):
        _fund(blockchain)
        assert blockchain.mine_block("miner") is not None
        info = blockchain.get_chain_info()
        assert info["block_count"] == 2
        assert info["block_height"] == 1
        assert info["utxo_count"] == 2
        assert (
            info["last_block_hash"] == blockchain.state.blocks[-1].get_hash().to_hex()
        )

    def test_get_pending_transactions(self, blockchain):
        """Test getting pending transactions."""
        # Add some pending transactions
        tx1 = Mock(spec=Transaction)
        tx2 = Mock(spec=Transaction)

        blockchain.state.pending_transactions = [tx1, tx2]

        pending = blockchain.get_pending_transactions()
        assert len(pending) == 2
        assert tx1 in pending
        assert tx2 in pending

    def test_clear_pending_transactions(self, blockchain):
        """Test clearing pending transactions."""
        # Add some pending transactions
        tx1 = Mock(spec=Transaction)
        tx2 = Mock(spec=Transaction)

        blockchain.state.pending_transactions = [tx1, tx2]
        assert len(blockchain.state.pending_transactions) == 2

        blockchain.clear_pending_transactions()
        assert len(blockchain.state.pending_transactions) == 0

    def test_get_state_snapshot(self, blockchain):
        _fund(blockchain)
        snapshot = blockchain.export_state()
        assert snapshot["block_height"] == 0
        assert len(snapshot["blocks"]) == 1
        assert len(snapshot["utxos"]) == 1
        assert snapshot["pending_transactions"] == []
        assert next(iter(snapshot["utxos"].values()))["amount"] == 1000
