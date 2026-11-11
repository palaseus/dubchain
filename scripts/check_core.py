#!/usr/bin/env python3
"""Run the verified core, wallet, runtime and test-infrastructure checks."""

import subprocess
import sys
from pathlib import Path

TESTS = [
    "tests/unit/test_validation_regressions.py",
    "tests/unit/test_runtime_regressions.py",
    "tests/unit/test_core_transaction.py",
    "tests/unit/test_core_blockchain.py",
    "tests/unit/test_blockchain_core.py",
    "tests/unit/test_core_consensus.py",
    "tests/unit/test_core_block.py",
    "tests/unit/test_core_block_validator.py",
    "tests/unit/test_wallet_mnemonic.py",
    "tests/unit/test_wallet_key_derivation.py",
    "tests/unit/test_wallet_hd_wallet.py",
    "tests/unit/test_wallet_multisig_wallet.py",
    "tests/unit/test_crypto_signatures.py",
    "tests/unit/test_testing_integration.py",
    "tests/unit/test_testing_infrastructure.py",
    "tests/unit/test_logging_aggregation.py",
    "tests/unit/test_logging_handlers.py",
    "tests/unit/test_sharding_types.py",
]

if __name__ == "__main__":
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "pytest", *TESTS, "--timeout=30", *sys.argv[1:]],
            cwd=Path(__file__).resolve().parents[1],
        )
    )
