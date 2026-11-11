"""RPC client failure boundaries and exact monetary conversion."""

import asyncio
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from unittest.mock import Mock

import pytest

from dubchain.bridge.chains.bitcoin.client import (
    BitcoinConfig,
    BitcoinRPCClient,
    BitcoinTransport,
    _satoshis,
)
from dubchain.bridge.chains.evm_queries import EVMTokenQueries
from dubchain.errors import ClientError


@contextmanager
def rpc_server(wrong_id=False):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.headers.get("Authorization") != "Basic dGVzdDp0ZXN0":
                self.send_response(401)
                self.end_headers()
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            result = {
                "getblockchaininfo": {"chain": "regtest"},
                "listunspent": [
                    {
                        "txid": "a" * 64,
                        "vout": 0,
                        "address": "owner",
                        "amount": "0.00000003",
                        "confirmations": 6,
                        "scriptPubKey": "00",
                    }
                ],
                "sendrawtransaction": "b" * 64,
            }.get(request["method"])
            response = json.dumps(
                {
                    "id": "wrong" if wrong_id else request["id"],
                    "result": result,
                    "error": None,
                }
            ).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(response)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield (
            BitcoinConfig(
                rpc_host="127.0.0.1",
                rpc_port=server.server_port,
                rpc_user="test",
                rpc_password="test",
                network="regtest",
            ),
            requests,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_rpc_wire_requests_and_exact_satoshi_balance():
    with rpc_server() as (config, requests):

        async def exercise():
            client = BitcoinRPCClient(config)
            assert await client.initialize()
            assert await client.get_balance("owner") == 3
            assert await client.send_raw_transaction("0100") == "b" * 64

        asyncio.run(exercise())
        assert [item["method"] for item in requests] == [
            "getblockchaininfo",
            "listunspent",
            "sendrawtransaction",
        ]
        assert requests[1]["params"] == [6, 9999999, ["owner"]]


def test_rpc_mismatched_receipt_and_remote_plaintext_are_rejected():
    with rpc_server(wrong_id=True) as (config, _):
        assert not BitcoinRPCClient(config).test_connection()
        with pytest.raises(ClientError):
            BitcoinTransport(config).getblockchaininfo()
    with pytest.raises(ValueError):
        BitcoinTransport(BitcoinConfig(rpc_host="example.com"))
    assert "secret-value" not in repr(BitcoinConfig(rpc_password="secret-value"))


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1", "0.000000001"])
def test_rpc_amounts_reject_invalid_precision_and_values(value):
    with pytest.raises(ClientError):
        _satoshis(value)


def test_evm_rpc_results_and_input_values_are_validated():
    client = EVMTokenQueries()
    client.web3 = Mock()
    contract = client.web3.eth.contract.return_value
    contract.functions.balanceOf.return_value.call.return_value = True
    address = "0x" + "1" * 40
    with pytest.raises(ClientError):
        client.get_token_balance(address, address)
    with pytest.raises(ValueError):
        client.get_token_balance(address, "invalid")
    with pytest.raises(ValueError):
        client.get_nft_owner(address, True)
