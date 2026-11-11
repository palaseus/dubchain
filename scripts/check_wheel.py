#!/usr/bin/env python3
"""Smoke-test the built wheel independently of the editable source checkout."""

from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from zipfile import ZipFile

SMOKE = r"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, sys.argv[1])
import dubchain
from dubchain.core.blockchain import Blockchain
from dubchain.core.ledger import DurableLedger
from dubchain.core.backup import backup_database
from dubchain.api.rest.app import create_app
from dubchain.network.tls_transport import TransportConfig
from dubchain.node import NodeSettings
assert Path(dubchain.__file__).is_relative_to(sys.argv[1]), dubchain.__file__
chain = Blockchain()
genesis = chain.create_genesis_block('wheel-smoke', 1000)
with TemporaryDirectory() as temporary:
    source, snapshot = Path(temporary) / 'node.db', Path(temporary) / 'snapshot.db'
    with DurableLedger(source, 'wheel-test', genesis) as ledger:
        assert ledger.balance('wheel-smoke') == 1000
        assert create_app(ledger, 'test-only-wheel-smoke-operator-token-' * 2) is not None
        backup_database(source, snapshot)
    with DurableLedger(snapshot, 'wheel-test', genesis) as restored:
        assert restored.balance('wheel-smoke') == 1000
assert TransportConfig('wheel-test').handshake().endswith(b'wheel-test')
print('Packaged imports, API construction, durable ledger, and backup restoration passed')
"""


def main():
    root = Path(__file__).resolve().parents[1]
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    wheels = list((root / "dist").glob(f"dubchain-{version}-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Build exactly one wheel for the current version first")
    with tarfile.open(root / "dist" / f"dubchain-{version}.tar.gz") as source:
        required = {
            f"dubchain-{version}/{path}"
            for path in (
                "deploy/README.md",
                "deploy/node.example.toml",
                "scripts/check_wheel.py",
                "scripts/check_managed_runtime.py",
                "tests/unit/conftest.py",
                "tests/unit/test_node_runtime.py",
            )
        }
        if not required <= set(source.getnames()):
            raise RuntimeError(
                "Source distribution is missing deployment or validation files"
            )
    with TemporaryDirectory() as directory, ZipFile(wheels[0]) as archive:
        entrypoints = archive.read(
            f"dubchain-{version}.dist-info/entry_points.txt"
        ).decode()
        if "dubchain-node = dubchain.node:main" not in entrypoints:
            raise RuntimeError("Managed node entry point missing from wheel")
        archive.extractall(directory)
        subprocess.run(
            [sys.executable, "-I", "-c", SMOKE, directory],
            cwd=directory,
            check=True,
            timeout=30,
        )


if __name__ == "__main__":
    main()
