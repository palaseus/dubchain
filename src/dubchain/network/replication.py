"""Bounded replication of an operator-selected canonical append-only chain.

Followers verify every block and refuse divergent histories. This profile has a
single operational publisher and manual, fenced failover; it is not permissionless
consensus or automatic fork choice.
"""

import asyncio

from ..core.codec import block_from_dict, transaction_from_dict, encode, decode
from ..core.ledger import LedgerConflict


class LedgerProtocol:
    def __init__(self, ledger, authorized_publishers=()):
        self.ledger = ledger
        self.authorized_publishers = frozenset(authorized_publishers)

    async def __call__(self, peer_fingerprint, payload):
        try:
            request = decode(payload)
            if not isinstance(request, dict):
                raise ValueError("Request must be an object")
            kind = request.get("type")
            if kind == "info" and set(request) == {"type"}:
                result = await asyncio.to_thread(self.ledger.info)
            elif kind == "block" and set(request) == {"type", "height"}:
                if (
                    type(request["height"]) is not int
                    or not 0 <= request["height"] < 2**63
                ):
                    raise ValueError("Invalid height")
                result = await asyncio.to_thread(self.ledger.block, request["height"])
            elif kind in {"submit_block", "submit_transaction"} and set(request) == {
                "type",
                "value",
            }:
                if peer_fingerprint not in self.authorized_publishers:
                    return encode({"ok": False, "error": "publication_not_authorized"})
                if kind == "submit_block":
                    result = await asyncio.to_thread(
                        self.ledger.append_block, block_from_dict(request["value"])
                    )
                else:
                    result = await asyncio.to_thread(
                        self.ledger.submit_transaction,
                        transaction_from_dict(request["value"]),
                    )
            else:
                raise ValueError("Unsupported request")
            return encode({"ok": True, "result": result})
        except LedgerConflict:
            return encode({"ok": False, "error": "stale_ledger"})
        except (ValueError, TypeError, KeyError, AttributeError):
            return encode({"ok": False, "error": "invalid_request"})


async def _request(connection, request):
    await connection.send(encode(request))
    response = decode(await connection.receive())
    if (
        not isinstance(response, dict)
        or set(response) != {"ok", "result"}
        or response["ok"] is not True
    ):
        raise ValueError("Remote ledger request rejected")
    return response["result"]


async def synchronize(connection, ledger, publisher_fingerprint, max_blocks=100):
    """Pull at most max_blocks from the pinned publisher, verifying each commit."""
    if type(max_blocks) is not int or not 1 <= max_blocks <= 1000:
        raise ValueError("Invalid synchronization batch size")
    if connection.peer_fingerprint != publisher_fingerprint:
        raise ValueError("Synchronization source is not the configured publisher")
    remote = await _request(connection, {"type": "info"})
    local = await asyncio.to_thread(ledger.info)
    if not isinstance(remote, dict) or remote.get("network_id") != local["network_id"]:
        raise ValueError("Remote network mismatch")
    height = remote.get("block_height")
    if type(height) is not int or not 0 <= height < 2**63:
        raise ValueError("Invalid remote height")
    if height < local["block_height"]:
        raise LedgerConflict("Publisher is behind local history; refuse rollback")
    remote_tip = remote.get("head_hash")
    if height == local["block_height"]:
        if remote_tip != local["head_hash"]:
            raise LedgerConflict(
                "Divergent canonical histories require operator resolution"
            )
        return {"imported": 0, "caught_up": True, "height": height}
    ancestor = block_from_dict(
        await _request(connection, {"type": "block", "height": local["block_height"]})
    )
    if ancestor.get_hash().to_hex() != local["head_hash"]:
        raise LedgerConflict("Publisher does not extend the local canonical history")
    stop = min(height, local["block_height"] + max_blocks)
    imported = 0
    for next_height in range(local["block_height"] + 1, stop + 1):
        block = block_from_dict(
            await _request(connection, {"type": "block", "height": next_height})
        )
        if block.header.block_height != next_height:
            raise ValueError("Publisher returned an unexpected block height")
        if next_height == height and block.get_hash().to_hex() != remote_tip:
            raise ValueError("Publisher tip does not match its advertised identity")
        if not await asyncio.to_thread(ledger.append_block, block):
            raise ValueError("Publisher block failed local validation")
        imported += 1
    return {"imported": imported, "caught_up": stop == height, "height": stop}
