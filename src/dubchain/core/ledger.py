"""Durable, serialized core ledger with replay verification and bounded mempool.

Only append-only canonical chain operation is supported. Fork choice and arbitrary
reorganizations are intentionally not exposed by this persistence boundary.
"""

from dataclasses import asdict, replace
import os
from pathlib import Path
import sqlite3
import threading

from .blockchain import Blockchain, BlockchainState
from .codec import (
    block_from_dict,
    block_to_dict,
    transaction_from_dict,
    transaction_to_dict,
    encode,
    decode,
)
from .consensus import ConsensusConfig


class LedgerConflict(RuntimeError):
    """Another writer advanced the chain; reopen or reload before retrying."""


class DurableLedger:
    def __init__(
        self,
        path,
        network_id,
        genesis,
        consensus=None,
        max_pending=1000,
        max_pending_bytes=16 * 1024 * 1024,
    ):
        if not isinstance(network_id, str) or not 1 <= len(network_id.encode()) <= 128:
            raise ValueError("A bounded network ID is required")
        if (
            type(max_pending) is not int
            or max_pending < 1
            or type(max_pending_bytes) is not int
            or max_pending_bytes < 1
        ):
            raise ValueError("Invalid mempool limits")
        self.network_id = network_id
        self.config = replace(consensus or ConsensusConfig())
        self.max_pending, self.max_pending_bytes = max_pending, max_pending_bytes
        self._lock = threading.RLock()
        self._closed = False
        self._chain = Blockchain(self.config)
        self._pending_bytes = 0
        path = Path(path).absolute()
        if path.is_symlink():
            raise ValueError("Ledger path must not be a symlink")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if path.stat().st_mode & 0o077:
                raise ValueError("Ledger permissions must restrict access to its owner")
        else:
            os.close(descriptor)
        self._database = sqlite3.connect(
            path, timeout=5, isolation_level=None, check_same_thread=False
        )
        try:
            self._database.execute("PRAGMA journal_mode=WAL")
            self._database.execute("PRAGMA synchronous=FULL")
            self._database.execute("BEGIN IMMEDIATE")
            self._database.execute(
                "CREATE TABLE IF NOT EXISTS ledger_metadata (key TEXT PRIMARY KEY, value BLOB NOT NULL)"
            )
            self._database.execute(
                "CREATE TABLE IF NOT EXISTS ledger_blocks (height INTEGER PRIMARY KEY, hash TEXT UNIQUE NOT NULL, payload BLOB NOT NULL)"
            )
            self._database.execute(
                "CREATE TABLE IF NOT EXISTS ledger_pending (hash TEXT PRIMARY KEY, payload BLOB NOT NULL)"
            )
            expected = {
                "schema": b"1",
                "network": network_id.encode(),
                "consensus": encode(asdict(self.config)),
                "genesis": genesis.get_hash().to_hex().encode(),
            }
            actual = dict(
                self._database.execute("SELECT key,value FROM ledger_metadata")
            )
            if not actual:
                if not self._chain.add_block(
                    block_from_dict(decode(encode(block_to_dict(genesis))))
                ):
                    raise ValueError("Invalid genesis block")
                self._database.executemany(
                    "INSERT INTO ledger_metadata VALUES (?,?)", expected.items()
                )
                self._database.execute(
                    "INSERT INTO ledger_blocks VALUES (?,?,?)",
                    (0, genesis.get_hash().to_hex(), encode(block_to_dict(genesis))),
                )
            elif actual != expected:
                raise ValueError(
                    "Ledger schema, network, consensus or genesis mismatch"
                )
            self._database.execute("COMMIT")
            self._load()
        except BaseException:
            if self._database.in_transaction:
                self._database.execute("ROLLBACK")
            self._database.close()
            self._closed = True
            raise

    def _load(self):
        self._database.execute("BEGIN")
        chain = Blockchain(self.config)
        for height, block_hash, payload in self._database.execute(
            "SELECT height,hash,payload FROM ledger_blocks ORDER BY height"
        ):
            block = block_from_dict(decode(payload))
            if (
                block.header.block_height != height
                or block.get_hash().to_hex() != block_hash
                or not chain.add_block(block)
            ):
                raise ValueError("Stored ledger block failed replay verification")
        if not chain.state.blocks:
            raise ValueError("Stored ledger has no genesis")
        total = 0
        for tx_hash, payload in self._database.execute(
            "SELECT hash,payload FROM ledger_pending ORDER BY rowid"
        ):
            transaction = transaction_from_dict(decode(payload))
            total += len(payload)
            if (
                transaction.get_hash().to_hex() != tx_hash
                or len(chain.state.pending_transactions) >= self.max_pending
                or total > self.max_pending_bytes
                or not chain.add_transaction(transaction)
            ):
                raise ValueError(
                    "Stored mempool failed validation or exceeds configured limits"
                )
        self._database.execute("COMMIT")
        self._chain, self._pending_bytes = chain, total

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Ledger is closed")

    def _candidate(self):
        candidate = Blockchain(self.config)
        state = self._chain.state
        candidate.state = BlockchainState(
            list(state.blocks),
            dict(state.utxos),
            list(state.pending_transactions),
            state.block_height,
            state.total_difficulty,
            state.last_block_time,
        )
        candidate._genesis_created = self._chain._genesis_created
        candidate.genesis_block = self._chain.genesis_block
        return candidate

    def _check_head(self):
        current = self._database.execute(
            "SELECT hash FROM ledger_blocks ORDER BY height DESC LIMIT 1"
        ).fetchone()
        if (
            current is None
            or current[0] != self._chain.state.blocks[-1].get_hash().to_hex()
        ):
            raise LedgerConflict(
                "Ledger advanced in another process; reopen before retrying"
            )
        # A second process may also have changed only the durable mempool.
        disk_pending = {
            row[0] for row in self._database.execute("SELECT hash FROM ledger_pending")
        }
        local_pending = {
            tx.get_hash().to_hex() for tx in self._chain.state.pending_transactions
        }
        if disk_pending != local_pending:
            raise LedgerConflict(
                "Mempool changed in another process; reopen before retrying"
            )

    def submit_transaction(self, transaction):
        payload = encode(transaction_to_dict(transaction))
        transaction = transaction_from_dict(decode(payload))
        with self._lock:
            self._check_open()
            if (
                len(self._chain.state.pending_transactions) >= self.max_pending
                or self._pending_bytes + len(payload) > self.max_pending_bytes
            ):
                raise ValueError("Mempool capacity exhausted")
            candidate = self._candidate()
            if not candidate.add_transaction(transaction):
                return False
            try:
                self._database.execute("BEGIN IMMEDIATE")
                self._check_head()
                self._database.execute(
                    "INSERT INTO ledger_pending VALUES (?,?)",
                    (transaction.get_hash().to_hex(), payload),
                )
                self._database.execute("COMMIT")
            except BaseException:
                if self._database.in_transaction:
                    self._database.execute("ROLLBACK")
                raise
            self._chain = candidate
            self._pending_bytes += len(payload)
            return True

    def append_block(self, block):
        payload = encode(block_to_dict(block))
        block = block_from_dict(decode(payload))
        with self._lock:
            self._check_open()
            candidate = self._candidate()
            if not candidate.add_block(block):
                return False
            remaining = [
                (tx.get_hash().to_hex(), encode(transaction_to_dict(tx)))
                for tx in candidate.state.pending_transactions
            ]
            try:
                self._database.execute("BEGIN IMMEDIATE")
                self._check_head()
                self._database.execute(
                    "INSERT INTO ledger_blocks VALUES (?,?,?)",
                    (block.header.block_height, block.get_hash().to_hex(), payload),
                )
                self._database.execute("DELETE FROM ledger_pending")
                self._database.executemany(
                    "INSERT INTO ledger_pending VALUES (?,?)", remaining
                )
                self._database.execute("COMMIT")
            except BaseException:
                if self._database.in_transaction:
                    self._database.execute("ROLLBACK")
                raise
            self._chain = candidate
            self._pending_bytes = sum(len(item[1]) for item in remaining)
            return True

    def info(self):
        with self._lock:
            self._check_open()
            self._check_head()
            return {
                "network_id": self.network_id,
                "head_hash": self._chain.state.blocks[-1].get_hash().to_hex(),
                **self._chain.get_chain_info(),
            }

    def balance(self, address):
        with self._lock:
            self._check_open()
            self._check_head()
            return self._chain.get_balance(address)

    def block(self, height):
        with self._lock:
            self._check_open()
            self._check_head()
            block = self._chain.get_block_by_height(height)
            return block_to_dict(block) if block else None

    def pending(self):
        with self._lock:
            self._check_open()
            self._check_head()
            return [
                transaction_to_dict(tx) for tx in self._chain.state.pending_transactions
            ]

    def close(self):
        with self._lock:
            if not self._closed:
                self._database.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
