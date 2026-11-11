"""ASGI tests of authentication, durable state and request resource limits."""

import asyncio

import httpx
import pytest
import pytest_asyncio

from dubchain.api.rest.app import ServiceLimits, create_app
from dubchain.core.blockchain import Blockchain
from dubchain.core.codec import block_to_dict, transaction_to_dict
from dubchain.core.consensus import ConsensusConfig
from dubchain.core.ledger import DurableLedger
from dubchain.crypto.signatures import PrivateKey

TOKEN = "test-only-operator-token-" * 2
AUTH = {"Authorization": "Bearer " + TOKEN}


@pytest_asyncio.fixture
async def service(tmp_path):
    chain = Blockchain(ConsensusConfig(min_block_interval=0, max_difficulty=8))
    chain.create_genesis_block("genesis", 1000000)
    ledger = DurableLedger(
        tmp_path / "chain.db", "test", chain.genesis_block, chain.config
    )
    app = create_app(ledger, TOKEN)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client:
            yield client, ledger, chain
    ledger.close()


@pytest.mark.asyncio
async def test_authentication_health_and_no_signing_endpoints(service):
    client, ledger, chain = service
    assert (await client.get("/health/live")).status_code == 200
    for path in ("/health/ready", "/v1/info", "/v1/mempool"):
        assert (await client.get(path)).status_code == 401
        assert (
            await client.get(path, headers={"Authorization": "Bearer incorrect"})
        ).status_code == 401
        assert (await client.get(path, headers=AUTH)).status_code == 200
    response = await client.get("/v1/info", headers=AUTH)
    assert response.json()["network_id"] == "test"
    assert response.headers["cache-control"] == "no-store"
    assert (await client.post("/wallets", headers=AUTH)).status_code == 404
    assert (await client.get("/docs", headers=AUTH)).status_code == 404


@pytest.mark.asyncio
async def test_service_accepts_signed_transactions_and_commits_blocks(service):
    client, ledger, chain = service
    alice = PrivateKey.generate()
    miner = alice.get_public_key().to_address()
    first = chain.mine_block(miner)
    response = await client.post("/v1/blocks", headers=AUTH, json=block_to_dict(first))
    assert response.status_code == 202
    transaction = chain.create_transfer_transaction(alice, "recipient", 1000, 10)
    response = await client.post(
        "/v1/transactions", headers=AUTH, json=transaction_to_dict(transaction)
    )
    assert response.status_code == 202
    assert response.json()["transaction_hash"] == transaction.get_hash().to_hex()
    assert (
        await client.post(
            "/v1/transactions", headers=AUTH, json=transaction_to_dict(transaction)
        )
    ).status_code == 422
    assert chain.add_transaction(transaction)
    mined = chain.mine_block(miner)
    assert (
        await client.post("/v1/blocks", headers=AUTH, json=block_to_dict(mined))
    ).status_code == 202
    assert (
        await client.get("/v1/balance", params={"address": "recipient"}, headers=AUTH)
    ).json()["balance"] == 1000
    assert (await client.get("/v1/mempool", headers=AUTH)).json() == []
    assert (await client.get("/v1/blocks/2", headers=AUTH)).json() == block_to_dict(
        mined
    )


@pytest.mark.asyncio
async def test_service_rejects_ambiguous_malformed_or_wrong_media_payloads(service):
    client, ledger, chain = service
    for data in (b"{}", b'{"header":{},"header":{}}', b'{"amount":NaN}', b"not json"):
        response = await client.post(
            "/v1/blocks",
            headers={**AUTH, "Content-Type": "application/json"},
            content=data,
        )
        assert response.status_code == 422
    assert (
        await client.post("/v1/blocks", headers=AUTH, content=b"{}")
    ).status_code == 415
    assert (await client.get("/v1/blocks/-1", headers=AUTH)).status_code == 422
    assert (await client.get("/v1/blocks/999", headers=AUTH)).status_code == 404
    assert ledger.info()["block_height"] == 0


@pytest.mark.asyncio
async def test_readiness_fails_closed_when_storage_is_unavailable(service):
    client, ledger, chain = service
    ledger.close()
    response = await client.get("/health/ready", headers=AUTH)
    assert response.status_code == 503
    assert "chain.db" not in response.text


@pytest.mark.asyncio
async def test_body_limit_applies_to_chunked_and_declared_requests(service):
    _, ledger, _ = service
    app = create_app(ledger, TOKEN, ServiceLimits(max_body_size=16))

    async def chunks():
        yield b"x" * 10
        yield b"x" * 10

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/v1/blocks", headers={**AUTH, "Content-Length": "9" * 5000}, content=b"{}"
        )
        assert response.status_code == 413
        assert (
            await client.post("/v1/blocks", headers=AUTH, content=chunks())
        ).status_code == 413
        assert (
            await client.post("/v1/blocks", headers=AUTH, content=b"x" * 20)
        ).status_code == 413


@pytest.mark.asyncio
async def test_slow_body_and_overload_are_bounded(service):
    _, ledger, _ = service
    started, release = asyncio.Event(), asyncio.Event()
    app = create_app(
        ledger, TOKEN, ServiceLimits(max_concurrent_requests=1, body_timeout=0.2)
    )

    async def slow_body():
        started.set()
        await release.wait()
        yield b"{}"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        task = asyncio.create_task(
            client.post("/v1/blocks", headers=AUTH, content=slow_body())
        )
        await started.wait()
        assert (await client.get("/v1/info", headers=AUTH)).status_code == 503
        assert (await task).status_code == 408
        assert (await client.get("/v1/info", headers=AUTH)).status_code == 200


@pytest.mark.asyncio
async def test_service_request_rate_is_enforced(service):
    _, ledger, _ = service
    app = create_app(ledger, TOKEN, ServiceLimits(burst=1, requests_per_second=0.001))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        assert (await client.get("/v1/info", headers=AUTH)).status_code == 200
        assert (await client.get("/v1/info", headers=AUTH)).status_code == 429


def test_service_requires_explicit_credentials_and_storage(monkeypatch):
    monkeypatch.delenv("DUBCHAIN_API_TOKEN", raising=False)
    with pytest.raises(ValueError, match="token"):
        create_app()
    monkeypatch.setenv("DUBCHAIN_API_TOKEN", TOKEN)
    monkeypatch.delenv("DUBCHAIN_DB", raising=False)
    with pytest.raises(ValueError, match="explicitly configured"):
        create_app()
