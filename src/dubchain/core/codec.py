"""Strict, bounded JSON wire format for complete signed transactions and blocks.

This format persists original cryptographic material. It is separate from the
canonical transaction bytes used to compute signatures and transaction IDs.
"""

from dataclasses import fields
import json

from ..crypto.hashing import Hash
from ..crypto.signatures import PublicKey, Signature
from .block import Block, BlockHeader
from .transaction import (
    Transaction,
    TransactionInput,
    TransactionOutput,
    TransactionType,
)

MAX_WIRE_SIZE = 4 * 1024 * 1024
MAX_ITEMS = 10000


def _hex(value):
    return None if value is None else value.hex()


def _bytes(value, size=None):
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > MAX_WIRE_SIZE or len(value) % 2:
        raise ValueError("Invalid hexadecimal payload")
    result = bytes.fromhex(value)
    if size is not None and len(result) != size:
        raise ValueError("Invalid binary field length")
    return result


def _integer(value, bits=64):
    if type(value) is not int or not 0 <= value < 2**bits:
        raise ValueError("Invalid unsigned integer")
    return value


def _address(value):
    if not isinstance(value, str) or not 0 < len(value.encode()) <= 256:
        raise ValueError("Invalid address")
    return value


def _keys(value, expected):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("Missing or unknown wire fields")


def transaction_to_dict(transaction):
    return {
        "inputs": [
            {
                "previous_tx_hash": item.previous_tx_hash.to_hex(),
                "output_index": item.output_index,
                "signature": item.signature.to_hex()
                if item.signature is not None
                else None,
                "public_key": item.public_key.to_hex()
                if item.public_key is not None
                else None,
                "script_sig": _hex(item.script_sig),
            }
            for item in transaction.inputs
        ],
        "outputs": [
            {
                "amount": item.amount,
                "recipient_address": item.recipient_address,
                "script_pubkey": _hex(item.script_pubkey),
                "contract_address": item.contract_address,
                "data": _hex(item.data),
            }
            for item in transaction.outputs
        ],
        "transaction_type": transaction.transaction_type.value,
        "timestamp": transaction.timestamp,
        "nonce": transaction.nonce,
        "gas_limit": transaction.gas_limit,
        "gas_price": transaction.gas_price,
        "data": _hex(transaction.data),
        "contract_code": _hex(transaction.contract_code),
    }


def transaction_from_dict(value):
    _keys(value, [item.name for item in fields(Transaction)])
    if not isinstance(value["inputs"], list) or not isinstance(value["outputs"], list):
        raise ValueError("Transaction members must be lists")
    if (
        not 0 <= len(value["inputs"]) <= MAX_ITEMS
        or not 1 <= len(value["outputs"]) <= MAX_ITEMS
    ):
        raise ValueError("Transaction member limit exceeded")
    inputs, outputs = [], []
    for item in value["inputs"]:
        _keys(item, [field.name for field in fields(TransactionInput)])
        inputs.append(
            TransactionInput(
                previous_tx_hash=Hash(_bytes(item["previous_tx_hash"], 32)),
                output_index=_integer(item["output_index"], 32),
                signature=Signature.from_bytes(_bytes(item["signature"], 64), b"")
                if item["signature"] is not None
                else None,
                public_key=PublicKey.from_bytes(_bytes(item["public_key"]))
                if item["public_key"] is not None
                else None,
                script_sig=_bytes(item["script_sig"]),
            )
        )
    for item in value["outputs"]:
        _keys(item, [field.name for field in fields(TransactionOutput)])
        outputs.append(
            TransactionOutput(
                amount=_integer(item["amount"]),
                recipient_address=_address(item["recipient_address"]),
                script_pubkey=_bytes(item["script_pubkey"]),
                contract_address=_address(item["contract_address"])
                if item["contract_address"] is not None
                else None,
                data=_bytes(item["data"]),
            )
        )
    return Transaction(
        inputs=inputs,
        outputs=outputs,
        transaction_type=TransactionType(value["transaction_type"]),
        timestamp=_integer(value["timestamp"]),
        nonce=_integer(value["nonce"]),
        gas_limit=_integer(value["gas_limit"]),
        gas_price=_integer(value["gas_price"]),
        data=_bytes(value["data"]),
        contract_code=_bytes(value["contract_code"]),
    )


def block_to_dict(block):
    header = {
        field.name: getattr(block.header, field.name) for field in fields(BlockHeader)
    }
    header["previous_hash"] = block.header.previous_hash.to_hex()
    header["merkle_root"] = block.header.merkle_root.to_hex()
    header["extra_data"] = _hex(block.header.extra_data)
    return {
        "header": header,
        "transactions": [transaction_to_dict(tx) for tx in block.transactions],
    }


def block_from_dict(value):
    _keys(value, ("header", "transactions"))
    header = value["header"]
    _keys(header, [field.name for field in fields(BlockHeader)])
    if (
        not isinstance(value["transactions"], list)
        or not 1 <= len(value["transactions"]) <= MAX_ITEMS
    ):
        raise ValueError("Block transaction count limit exceeded")
    values = {}
    for name, item in header.items():
        if name in {"previous_hash", "merkle_root"}:
            values[name] = Hash(_bytes(item, 32))
        elif name == "extra_data":
            values[name] = _bytes(item)
        else:
            values[name] = _integer(
                item, 32 if name in {"version", "difficulty"} else 64
            )
    if values["difficulty"] > 256:
        raise ValueError("Difficulty exceeds hash width")
    return Block(
        BlockHeader(**values),
        [transaction_from_dict(tx) for tx in value["transactions"]],
    )


def encode(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if len(payload) > MAX_WIRE_SIZE:
        raise ValueError("Wire payload size limit exceeded")
    return payload


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def decode(payload):
    if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_WIRE_SIZE:
        raise ValueError("Invalid wire payload size")
    try:
        return json.loads(
            payload,
            object_pairs_hook=_unique_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(
                ValueError("Nonfinite JSON value")
            ),
        )
    except (UnicodeError, RecursionError) as error:
        raise ValueError("Invalid wire payload") from error
