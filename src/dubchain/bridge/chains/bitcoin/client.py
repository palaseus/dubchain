"""
Bitcoin blockchain integration for DubChain bridge.

This module provides comprehensive Bitcoin integration including:
- Bitcoin Core RPC client
- UTXO management
- Transaction handling
- SegWit support
- Multi-signature transactions
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import hashlib
import base64

from ....errors import ClientError
from ....logging import get_logger

logger = get_logger(__name__)


@dataclass
class BitcoinConfig:
    """Configuration for Bitcoin RPC client."""

    rpc_host: str = "localhost"
    rpc_port: int = 8332
    rpc_user: str = ""
    rpc_password: str = field(default="", repr=False)
    rpc_timeout: int = 30
    network: str = "mainnet"  # "mainnet", "testnet", "regtest"
    enable_segwit: bool = True
    min_confirmations: int = 6


@dataclass
class UTXO:
    """Unspent Transaction Output."""

    txid: str
    vout: int
    amount_satoshi: int
    script_pubkey: str
    confirmations: int
    address: Optional[str] = None


@dataclass
class BitcoinTransaction:
    """Bitcoin transaction."""

    txid: str
    hex: str = ""
    confirmations: int = 0
    time: int = 0
    fee: int = 0
    blocktime: Optional[int] = None
    blockhash: Optional[str] = None
    inputs: List[Dict[str, Any]] = field(default_factory=list)
    outputs: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BitcoinBlock:
    """Bitcoin block."""

    hash: str
    height: int
    time: int
    tx_count: int
    size: int
    weight: int
    previousblockhash: Optional[str] = None
    nextblockhash: Optional[str] = None


class BitcoinTransport:
    """Bounded JSON-RPC over verified HTTPS or loopback HTTP."""

    def __init__(self, config):
        from urllib.parse import urlsplit
        import ipaddress

        host = config.rpc_host
        url = host if "://" in host else f"http://{host}:{config.rpc_port}"
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Invalid Bitcoin RPC endpoint")
        try:
            loopback = (
                parsed.hostname == "localhost"
                or ipaddress.ip_address(parsed.hostname).is_loopback
            )
        except ValueError:
            loopback = False
        if parsed.scheme != "https" and not loopback:
            raise ValueError("Remote Bitcoin RPC requires HTTPS")
        if type(config.rpc_timeout) is not int or not 0 < config.rpc_timeout <= 300:
            raise ValueError("Invalid Bitcoin RPC timeout")
        self.url, self.config = url, config

    def call(self, method, *params):
        from decimal import Decimal
        from urllib.request import Request, build_opener, HTTPRedirectHandler
        from urllib.error import URLError
        import secrets

        if not self.config.rpc_user or not self.config.rpc_password:
            raise ClientError("Bitcoin RPC credentials must be configured")

        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        request_id = secrets.token_hex(16)
        payload = json.dumps(
            {
                "jsonrpc": "1.0",
                "id": request_id,
                "method": method,
                "params": list(params),
            },
            allow_nan=False,
        ).encode()
        authorization = base64.b64encode(
            f"{self.config.rpc_user}:{self.config.rpc_password}".encode()
        ).decode()
        request = Request(
            self.url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Basic " + authorization,
            },
        )
        try:
            with build_opener(NoRedirect()).open(
                request, timeout=self.config.rpc_timeout
            ) as response:
                body = response.read(16 * 1024 * 1024 + 1)
            if len(body) > 16 * 1024 * 1024:
                raise ClientError("Bitcoin RPC response exceeds size limit")
            value = json.loads(body, parse_float=Decimal)
            if (
                not isinstance(value, dict)
                or value.get("id") != request_id
                or value.get("error") is not None
                or "result" not in value
            ):
                raise ClientError(
                    "Bitcoin RPC rejected request or returned an invalid response"
                )
            return value["result"]
        except (URLError, OSError, ValueError) as error:
            raise ClientError("Bitcoin RPC request failed") from error

    def __getattr__(self, method):
        if method.startswith("_"):
            raise AttributeError(method)
        return lambda *params: self.call(method, *params)


def _satoshis(value):
    from decimal import Decimal, InvalidOperation

    try:
        amount = Decimal(str(value)) * 100000000
        if not amount.is_finite() or amount < 0 or amount != amount.to_integral_value():
            raise ValueError("Invalid Bitcoin amount")
        return int(amount)
    except (InvalidOperation, ValueError) as error:
        raise ClientError("Invalid Bitcoin amount returned by RPC") from error


class BitcoinRPCClient:
    """Asynchronous Bitcoin Core client with no simulated ledger responses."""

    def __init__(self, config):
        self.config = config
        self.rpc_client = BitcoinTransport(config)
        self._initialized = False

    def test_connection(self):
        try:
            info = self.rpc_client.getblockchaininfo()
            expected = {
                "mainnet": "main",
                "testnet": "test",
                "regtest": "regtest",
                "signet": "signet",
            }
            return isinstance(info, dict) and info.get("chain") == expected.get(
                self.config.network
            )
        except Exception:
            return False

    async def initialize(self):
        self._initialized = await asyncio.to_thread(self.test_connection)
        return self._initialized

    async def get_utxos(self, address):
        rows = await asyncio.to_thread(
            self.rpc_client.listunspent,
            self.config.min_confirmations,
            9999999,
            [address],
        )
        if not isinstance(rows, list) or len(rows) > 100000:
            raise ClientError("Invalid UTXO response")
        result = []
        for row in rows:
            if (
                row.get("address") != address
                or type(row.get("vout")) is not int
                or row["vout"] < 0
                or type(row.get("confirmations")) is not int
                or row["confirmations"] < self.config.min_confirmations
            ):
                raise ClientError("Invalid UTXO member")
            result.append(
                UTXO(
                    row["txid"],
                    row["vout"],
                    _satoshis(row["amount"]),
                    row["scriptPubKey"],
                    row["confirmations"],
                    row["address"],
                )
            )
        return result

    async def get_balance(self, address):
        return sum(item.amount_satoshi for item in await self.get_utxos(address))

    async def get_address_info(self, address):
        return await asyncio.to_thread(self.rpc_client.getaddressinfo, address)

    async def create_multisig_address(self, public_keys, required):
        from ....crypto.signatures import PublicKey

        if (
            type(required) is not int
            or not 1 <= required <= len(public_keys) <= 20
            or len(set(public_keys)) != len(public_keys)
        ):
            raise ValueError("Invalid multisig threshold or keys")
        for key in public_keys:
            PublicKey.from_hex(key)
        return await asyncio.to_thread(
            self.rpc_client.createmultisig, required, list(public_keys)
        )

    async def get_transaction(self, txid):
        row = await asyncio.to_thread(self.rpc_client.getrawtransaction, txid, True)
        if not isinstance(row, dict) or row.get("txid") != txid:
            raise ClientError("Invalid transaction response")
        return BitcoinTransaction(
            txid=txid,
            hex=row["hex"],
            confirmations=row.get("confirmations", 0),
            time=row.get("time", 0),
            blocktime=row.get("blocktime"),
            blockhash=row.get("blockhash"),
            inputs=row.get("vin", []),
            outputs=row.get("vout", []),
        )

    async def get_block(self, block_hash):
        row = await asyncio.to_thread(self.rpc_client.getblock, block_hash, 1)
        if not isinstance(row, dict) or row.get("hash") != block_hash:
            raise ClientError("Invalid block response")
        return BitcoinBlock(
            hash=block_hash,
            height=row["height"],
            time=row["time"],
            tx_count=len(row["tx"]),
            size=row["size"],
            weight=row["weight"],
            previousblockhash=row.get("previousblockhash"),
            nextblockhash=row.get("nextblockhash"),
        )

    async def send_raw_transaction(self, raw_tx_hex):
        if (
            not isinstance(raw_tx_hex, str)
            or not raw_tx_hex
            or len(raw_tx_hex) > 8 * 1024 * 1024
        ):
            raise ValueError("Invalid raw transaction")
        bytes.fromhex(raw_tx_hex)
        result = await asyncio.to_thread(self.rpc_client.sendrawtransaction, raw_tx_hex)
        if not isinstance(result, str) or len(result) != 64:
            raise ClientError("Invalid broadcast receipt")
        bytes.fromhex(result)
        return result

    async def estimate_fee(self, target_blocks=6):
        if type(target_blocks) is not int or not 1 <= target_blocks <= 1008:
            raise ValueError("Invalid fee estimate target")
        result = await asyncio.to_thread(
            self.rpc_client.estimatesmartfee, target_blocks
        )
        if not isinstance(result, dict) or "feerate" not in result:
            raise ClientError("Fee estimate unavailable")
        return _satoshis(result["feerate"]) / 1000

    async def get_network_info(self):
        return await asyncio.to_thread(self.rpc_client.getnetworkinfo)

    async def cleanup(self):
        self._initialized = False


BitcoinClient = BitcoinRPCClient


__all__ = [
    "BitcoinRPCClient",
    "BitcoinClient",
    "BitcoinConfig",
    "BitcoinTransaction",
    "BitcoinBlock",
    "UTXO",
]
