"""Restart, corruption, concurrent writer and failed commit boundaries."""

from dataclasses import replace
import sqlite3

import pytest

from dubchain.core.blockchain import Blockchain
from dubchain.core.codec import (
    block_from_dict,
    block_to_dict,
    transaction_from_dict,
    transaction_to_dict,
    encode,
    decode,
)
from dubchain.core.consensus import ConsensusConfig
from dubchain.core.ledger import DurableLedger, LedgerConflict
from dubchain.crypto.signatures import PrivateKey


@pytest.fixture
def chain():
    config = ConsensusConfig(min_block_interval=0, max_difficulty=8)
    chain = Blockchain(config)
    chain.create_genesis_block("genesis", 1000000)
    return chain


def test_restart_replays_signed_chain_and_durable_mempool(tmp_path, chain):
    genesis = chain.genesis_block
    alice = PrivateKey.generate()
    address = alice.get_public_key().to_address()
    recipient = PrivateKey.generate().get_public_key().to_address()
    block = chain.mine_block(address)
    path = tmp_path / "chain.db"
    with DurableLedger(path, "test", genesis, chain.config) as ledger:
        assert ledger.append_block(block)
        transaction = chain.create_transfer_transaction(alice, recipient, 1000, 10)
        assert ledger.submit_transaction(transaction)
        txid = transaction.get_hash()
    with DurableLedger(path, "test", genesis, chain.config) as ledger:
        assert len(ledger.pending()) == 1
        loaded = transaction_from_dict(ledger.pending()[0])
        assert loaded.get_hash() == txid
        assert chain.add_transaction(loaded)
        mined = chain.mine_block(address)
        assert ledger.append_block(mined)
        assert ledger.balance(recipient) == 1000
        assert not ledger.pending()
        head = ledger.info()["head_hash"]
    with DurableLedger(path, "test", genesis, chain.config) as ledger:
        assert ledger.info()["head_hash"] == head
        assert ledger.balance(recipient) == 1000
        assert not ledger.pending()


def test_failed_disk_commit_never_publishes_memory_state(tmp_path, chain):
    block = chain.mine_block("miner")
    with DurableLedger(
        tmp_path / "chain.db", "test", chain.genesis_block, chain.config
    ) as ledger:
        before = ledger.info()
        ledger._database.execute(
            "CREATE TRIGGER reject_block BEFORE INSERT ON ledger_blocks BEGIN SELECT RAISE(ABORT, 'disk failure'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_block(block)
        assert ledger.info() == before
        assert ledger.block(1) is None
        ledger._database.execute("DROP TRIGGER reject_block")
        assert ledger.append_block(block)


def test_two_writers_cannot_silently_diverge(tmp_path, chain):
    path = tmp_path / "chain.db"
    first = DurableLedger(path, "test", chain.genesis_block, chain.config)
    second = DurableLedger(path, "test", chain.genesis_block, chain.config)
    try:
        block = chain.mine_block("miner")
        assert first.append_block(block)
        with pytest.raises(LedgerConflict):
            second.append_block(block)
        with pytest.raises(LedgerConflict):
            second.info()
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("attack", ["network", "genesis", "consensus", "corruption"])
def test_restart_rejects_changed_identity_parameters_and_corruption(
    tmp_path, chain, attack
):
    path = tmp_path / "chain.db"
    genesis, config, network = chain.genesis_block, chain.config, "test"
    DurableLedger(path, network, genesis, config).close()
    if attack == "network":
        network = "other"
    elif attack == "consensus":
        config = replace(config, max_transactions_per_block=3)
    elif attack == "genesis":
        other = Blockchain(config)
        genesis = other.create_genesis_block("different", 1000000)
    else:
        connection = sqlite3.connect(path)
        connection.execute(
            "UPDATE ledger_blocks SET payload=? WHERE height=0", (b"{}",)
        )
        connection.commit()
        connection.close()
    with pytest.raises(ValueError):
        DurableLedger(path, network, genesis, config)


def test_bounded_mempool_and_rejected_transactions_do_not_change_state(tmp_path, chain):
    alice = PrivateKey.generate()
    block = chain.mine_block(alice.get_public_key().to_address())
    with DurableLedger(
        tmp_path / "chain.db", "test", chain.genesis_block, chain.config, max_pending=1
    ) as ledger:
        assert ledger.append_block(block)
        tx = chain.create_transfer_transaction(alice, "recipient", 10, 1)
        assert ledger.submit_transaction(tx)
        with pytest.raises(ValueError, match="capacity"):
            ledger.submit_transaction(tx)
        assert len(ledger.pending()) == 1


def test_strict_codec_roundtrip_and_malformed_wire_rejection(chain):
    block = chain.genesis_block
    assert (
        block_from_dict(decode(encode(block_to_dict(block)))).get_hash()
        == block.get_hash()
    )
    with pytest.raises(ValueError, match="Duplicate"):
        decode(b'{"field":1,"field":2}')
    with pytest.raises(ValueError):
        decode(b'{"field":NaN}')
    data = transaction_to_dict(block.transactions[0])
    data["outputs"][0]["amount"] = True
    with pytest.raises(ValueError):
        transaction_from_dict(data)
    data = block_to_dict(block)
    data["header"]["difficulty"] = 2**31
    with pytest.raises(ValueError):
        block_from_dict(data)


def test_closed_ledger_fails_explicitly(tmp_path, chain):
    ledger = DurableLedger(
        tmp_path / "chain.db", "test", chain.genesis_block, chain.config
    )
    ledger.close()
    with pytest.raises(RuntimeError, match="closed"):
        ledger.info()


def test_online_backup_restores_committed_wal_and_durable_pending(tmp_path, chain):
    from dubchain.core.backup import backup_database
    source, destination = tmp_path / 'live.db', tmp_path / 'snapshot.db'
    alice = PrivateKey.generate()
    recipient = PrivateKey.generate().get_public_key().to_address()
    block = chain.mine_block(alice.get_public_key().to_address())
    with DurableLedger(source, 'test', chain.genesis_block, chain.config) as ledger:
        assert ledger.append_block(block)
        transaction = chain.create_transfer_transaction(alice, recipient, 1000, 10)
        assert ledger.submit_transaction(transaction)
        before = ledger.info()
        assert backup_database(source, destination) == destination
        assert destination.stat().st_mode & 0o777 == 0o600
        with DurableLedger(destination, 'test', chain.genesis_block, chain.config) as restored:
            assert restored.info() == before
            assert restored.pending() == ledger.pending()
        previous = destination.read_bytes()
        with pytest.raises(FileExistsError):
            backup_database(source, destination)
        assert destination.read_bytes() == previous
    assert not list(tmp_path.glob('.dubchain-backup-*'))


def test_backup_rejects_missing_or_unrelated_database_without_output(tmp_path):
    from dubchain.core.backup import backup_database
    source, destination = tmp_path / 'missing.db', tmp_path / 'snapshot.db'
    with pytest.raises(ValueError):
        backup_database(source, destination)
    assert not source.exists() and not destination.exists()
    with sqlite3.connect(source) as database:
        database.execute('CREATE TABLE unrelated (value TEXT)')
    with pytest.raises(ValueError):
        backup_database(source, destination)
    assert not destination.exists()
    assert not list(tmp_path.glob('.dubchain-backup-*'))
