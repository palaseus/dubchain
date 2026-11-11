#!/usr/bin/env python3
"""Verify the embedded ledger, private API and managed TLS runtime."""

import subprocess
import sys
from pathlib import Path

TESTS = [
    "tests/unit/test_durable_ledger.py",
    "tests/unit/test_network_security.py",
    "tests/unit/test_network_security_regressions.py",
    "tests/unit/test_api_auth_regressions.py",
    "tests/unit/test_core_rest_service.py",
    "tests/unit/test_tls_transport.py",
    "tests/unit/test_node_runtime.py",
]

if __name__ == "__main__":
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", "pytest", *TESTS, "--timeout=30", *sys.argv[1:]],
            cwd=Path(__file__).resolve().parents[1],
        )
    )
