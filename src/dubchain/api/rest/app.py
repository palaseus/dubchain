"""Authenticated core REST service with explicit ownership and bounded requests.

Factory mode requires DUBCHAIN_DB, DUBCHAIN_GENESIS, DUBCHAIN_NETWORK_ID and
DUBCHAIN_API_TOKEN. No wallets or private signing keys are loaded by this service.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hmac
import math
import os
from pathlib import Path
import sqlite3
import time

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from ...core.codec import block_from_dict, transaction_from_dict, decode
from ...core.ledger import DurableLedger, LedgerConflict


@dataclass(frozen=True)
class ServiceLimits:
    max_body_size: int = 1024 * 1024
    max_concurrent_requests: int = 16
    body_timeout: float = 5.0
    requests_per_second: float = 50.0
    burst: int = 100

    def __post_init__(self):
        for name in ("max_body_size", "max_concurrent_requests", "burst"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"Invalid {name}")
        for name in ("body_timeout", "requests_per_second"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {name}")


class RequestBoundary:
    def __init__(self, app, token, limits):
        self.app, self.token, self.limits = app, token.encode(), limits
        self._active = 0
        self._tokens = float(limits.burst)
        self._updated = time.monotonic()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers", [])
        if scope["path"] != "/health/live":
            credentials = [
                value for name, value in headers if name.lower() == b"authorization"
            ]
            if (
                len(credentials) != 1
                or len(credentials[0]) > 1024
                or not hmac.compare_digest(credentials[0], b"Bearer " + self.token)
            ):
                await JSONResponse(
                    {"detail": "Authentication required"},
                    401,
                    headers={"WWW-Authenticate": "Bearer"},
                )(scope, receive, send)
                return
        now = time.monotonic()
        self._tokens = min(
            self.limits.burst,
            self._tokens + (now - self._updated) * self.limits.requests_per_second,
        )
        self._updated = now
        if self._tokens < 1:
            await JSONResponse(
                {"detail": "Request rate limit exceeded"},
                429,
                headers={"Retry-After": "1"},
            )(scope, receive, send)
            return
        self._tokens -= 1
        if self._active >= self.limits.max_concurrent_requests:
            await JSONResponse({"detail": "Service capacity exhausted"}, 503)(
                scope, receive, send
            )
            return
        self._active += 1
        try:
            lengths = [
                value for name, value in headers if name.lower() == b"content-length"
            ]
            if len(lengths) > 1 or (
                lengths
                and (
                    len(lengths[0]) > 20
                    or not lengths[0].isdigit()
                    or int(lengths[0]) > self.limits.max_body_size
                )
            ):
                await JSONResponse(
                    {"detail": "Invalid or excessive content length"}, 413
                )(scope, receive, send)
                return
            body = bytearray()
            try:
                async with asyncio.timeout(self.limits.body_timeout):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > self.limits.max_body_size:
                            await JSONResponse(
                                {"detail": "Request body too large"}, 413
                            )(scope, receive, send)
                            return
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except asyncio.TimeoutError:
                await JSONResponse({"detail": "Request body deadline exceeded"}, 408)(
                    scope, receive, send
                )
                return
            delivered = False

            async def buffered_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {
                        "type": "http.request",
                        "body": bytes(body),
                        "more_body": False,
                    }
                return await receive()

            async def secured_send(message):
                if message["type"] == "http.response.start":
                    message["headers"] = [
                        *message.get("headers", []),
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                    ]
                await send(message)

            await self.app(scope, buffered_receive, secured_send)
        finally:
            self._active -= 1


def _token(value):
    if (
        not isinstance(value, str)
        or not 32 <= len(value) <= 256
        or not value.isascii()
        or any(char.isspace() for char in value)
    ):
        raise ValueError("A 32-256 character high-entropy API token is required")
    return value


def create_app(ledger=None, token=None, limits=None, read_only=False, readiness=None):
    """Create a private service. Explicitly provided ledgers remain caller-owned."""
    owned = ledger is None
    token = _token(token if token is not None else os.environ.get("DUBCHAIN_API_TOKEN"))
    limits = limits or ServiceLimits()
    if owned:
        database = os.environ.get("DUBCHAIN_DB")
        genesis_file = os.environ.get("DUBCHAIN_GENESIS")
        network = os.environ.get("DUBCHAIN_NETWORK_ID")
        if not all((database, genesis_file, network)):
            raise ValueError(
                "Database path, genesis path and network ID must be explicitly configured"
            )
        with Path(genesis_file).open("rb") as handle:
            genesis = block_from_dict(decode(handle.read(4 * 1024 * 1024 + 1)))
        ledger = DurableLedger(database, network, genesis)

    @asynccontextmanager
    async def lifespan(app):
        try:
            await run_in_threadpool(ledger.info)
            yield
        finally:
            if owned:
                await run_in_threadpool(ledger.close)

    app = FastAPI(
        title="DubChain Core",
        version="0.3.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(RequestBoundary, token=token, limits=limits)

    @app.exception_handler(LedgerConflict)
    async def conflict_handler(request, error):
        return JSONResponse(
            {"detail": "Ledger changed in another process; restart this worker"}, 409
        )

    @app.exception_handler(sqlite3.Error)
    async def storage_handler(request, error):
        return JSONResponse({"detail": "Ledger storage unavailable"}, 503)

    @app.exception_handler(RuntimeError)
    async def unavailable_handler(request, error):
        return JSONResponse({"detail": "Ledger unavailable"}, 503)

    @app.get("/health/live")
    async def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    async def ready():
        await run_in_threadpool(ledger.info)
        if readiness is not None and not await run_in_threadpool(readiness):
            raise HTTPException(503, "Replica is not synchronized")
        return {"status": "ready"}

    @app.get("/v1/info")
    async def info():
        return await run_in_threadpool(ledger.info)

    @app.get("/v1/balance")
    async def balance(address: str = Query(min_length=1, max_length=256)):
        return {
            "address": address,
            "balance": await run_in_threadpool(ledger.balance, address),
        }

    @app.get("/v1/blocks/{height}")
    async def block(height: int):
        if not 0 <= height < 2**63:
            raise HTTPException(422, "Invalid height")
        result = await run_in_threadpool(ledger.block, height)
        if result is None:
            raise HTTPException(404, "Block not found")
        return result

    @app.get("/v1/mempool")
    async def pending():
        return await run_in_threadpool(ledger.pending)

    async def payload(request):
        if (
            request.headers.get("content-type", "").split(";")[0].strip().lower()
            != "application/json"
        ):
            raise HTTPException(415, "JSON content type required")
        try:
            return decode(await request.body())
        except ValueError as error:
            raise HTTPException(422, "Invalid JSON payload") from error

    @app.post("/v1/transactions", status_code=202)
    async def submit_transaction(request: Request):
        if read_only:
            raise HTTPException(403, "This replica is read only")
        try:
            transaction = transaction_from_dict(await payload(request))
            accepted = await run_in_threadpool(ledger.submit_transaction, transaction)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise HTTPException(
                422, "Invalid transaction or mempool capacity exceeded"
            ) from error
        if not accepted:
            raise HTTPException(422, "Transaction rejected")
        return {"transaction_hash": transaction.get_hash().to_hex()}

    @app.post("/v1/blocks", status_code=202)
    async def submit_block(request: Request):
        if read_only:
            raise HTTPException(403, "This replica is read only")
        try:
            block = block_from_dict(await payload(request))
            accepted = await run_in_threadpool(ledger.append_block, block)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise HTTPException(422, "Invalid block") from error
        if not accepted:
            raise HTTPException(422, "Block rejected")
        return {"block_hash": block.get_hash().to_hex()}

    return app
