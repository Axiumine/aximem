# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""End-to-end tests (real Qdrant node) for token cache lifetime and identity claims

Drives the real REST routes with real verifiers (JWT signature checking, the FastMCP
introspection verifier talking to a fake IdP) and the real Qdrant repository:

- a JWT that expires before TOKEN_CACHE_TTL_SECONDS is rejected once expired, cache or not
- TOKEN_CACHE_ENABLED=false makes a revoked introspected token fail on the very next request
- TOKEN_CACHE_MAX_SIZE=0 does not break authenticated requests
- a signature-verified token whose `sub` is not a string is refused with 401 (FastMCP 4 checks it, RFC 7519)
"""
import asyncio
from unittest.mock import patch

import pytest
from fastmcp.server.auth.providers.jwt import JWTVerifier, RSAKeyPair
from qdrant_client import models as qm

from app.config.auth import build_auth_provider
from app.config.settings import settings
from app.middleware.auth import TokenCache
from app.models.tenant_models import Tenant

ISSUER = "https://idp.example.test"
AUDIENCE = "aximem-test"


@pytest.fixture
def jwt_keys():
    return RSAKeyPair.generate()


@pytest.fixture
def jwt_app(qdrant_app, jwt_keys):
    """The app with a real JWT verifier and the same TokenCache wiring as main.py"""
    qdrant_app.auth = JWTVerifier(public_key=jwt_keys.public_key, issuer=ISSUER, audience=AUDIENCE)
    qdrant_app.token_cache = TokenCache(ttl_seconds=300, max_size=1000)
    return qdrant_app


MEMORY = {
    "title": "Stored by a token",
    "content": "Content stored by a request that carries a token",
    "context": "Tenant naming",
    "keywords": ["token"],
    "tags": ["auth"],
    "importance": 5,
}


async def stored_for(raw_qdrant, name: str) -> int:
    """How many memories the named tenant has stored (tenant ids are unique to each test)."""
    condition = qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=str(Tenant(name).id)))
    collection = f"{settings.QDRANT_COLLECTION_PREFIX}_memories"
    return (await raw_qdrant.count(collection, count_filter=qm.Filter(must=[condition]))).count


def mint(keys: RSAKeyPair, subject, expires_in_seconds: int = 3600, **claims) -> str:
    return keys.create_token(
        subject=subject,
        issuer=ISSUER,
        audience=AUDIENCE,
        expires_in_seconds=expires_in_seconds,
        additional_claims={"sub": subject, **claims},
    )


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ============================================
# Cache lifetime follows the token expiry
# ============================================


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_enabled", [True, False])
async def test_expired_jwt_is_rejected_whether_or_not_the_cache_is_enabled(
    http_client, jwt_app, jwt_keys, cache_enabled,
):
    """The cache (default TTL 300s) must not keep an expired JWT authenticated"""
    if not cache_enabled:
        jwt_app.token_cache = None
    headers = bearer(mint(jwt_keys, "short-lived-user", expires_in_seconds=2, name="Short", email="s@example.com"))

    with patch.object(settings, "TOKEN_CACHE_ENABLED", cache_enabled):
        first = await http_client.get("/api/v1/memories", headers=headers)
        assert first.status_code == 200

        await asyncio.sleep(2.2)  # exp is an integer second <= 2s after minting

        second = await http_client.get("/api/v1/memories", headers=headers)

    assert second.status_code == 401, "expired token was served from the token cache"


@pytest.mark.asyncio
async def test_valid_jwt_is_still_served_from_the_cache(http_client, jwt_app, jwt_keys):
    """Capping at the token expiry must not defeat caching of tokens that are still valid"""
    headers = bearer(mint(jwt_keys, "cached-user", name="Cached", email="c@example.com"))

    with patch.object(settings, "TOKEN_CACHE_ENABLED", True):
        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200
        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200

    assert jwt_app.token_cache.stats["hits"] == 1
    assert jwt_app.token_cache.stats["size"] == 1


# ============================================
# TOKEN_CACHE_ENABLED=false and the introspection verifier
# ============================================


class FakeIdP:
    """Stand-in for the IdP introspection endpoint; the token can be revoked"""

    def __init__(self):
        self.active = True
        self.calls = 0


def fake_async_client(idp: FakeIdP):
    class _Response:
        status_code = 200
        text = ""

        def json(self):
            if not idp.active:
                return {"active": False}
            return {
                "active": True, "sub": "introspected-user", "client_id": "aximem",
                "name": "Introspected", "email": "introspected@example.test",
                # api:read is the verifier's own requirement; the Aximem scope is what the routes check
                "scope": "api:read read",
            }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, data=None, headers=None):
            idp.calls += 1
            return _Response()

    return _FakeAsyncClient


def build_introspection_verifier(idp: FakeIdP, cache_enabled: bool, ttl_seconds: int = 300):
    """Build the real introspection verifier through the factory; only the IdP network edge is faked"""
    with (
        patch.object(settings, "AUTH_MODE", "introspection"),
        patch.object(settings, "FASTMCP_SERVER_AUTH_INTROSPECTION_URL", "https://idp.example.test/introspect"),
        patch.object(settings, "FASTMCP_SERVER_AUTH_INTROSPECTION_CLIENT_ID", "aximem"),
        patch.object(settings, "FASTMCP_SERVER_AUTH_INTROSPECTION_CLIENT_SECRET", "secret"),
        patch.object(settings, "FASTMCP_SERVER_AUTH_INTROSPECTION_REQUIRED_SCOPES", ""),
        patch.object(settings, "TOKEN_CACHE_ENABLED", cache_enabled),
        patch.object(settings, "TOKEN_CACHE_TTL_SECONDS", ttl_seconds),
        patch.object(settings, "TOKEN_CACHE_MAX_SIZE", 1000),
    ):
        return build_auth_provider()


@pytest.mark.asyncio
async def test_revoked_token_rejected_immediately_when_token_cache_disabled(http_client, qdrant_app):
    idp = FakeIdP()
    with (
        patch("fastmcp.server.auth.providers.introspection.httpx2.AsyncClient", fake_async_client(idp)),
        patch.object(settings, "TOKEN_CACHE_ENABLED", False),
    ):
        qdrant_app.auth = build_introspection_verifier(idp, cache_enabled=False)
        qdrant_app.token_cache = None  # what main.py does when TOKEN_CACHE_ENABLED=false
        headers = bearer("opaque-token")

        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200
        assert idp.calls == 1

        idp.active = False  # revoked at the IdP

        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 401
        assert idp.calls == 2, "introspection result was served from the verifier's cache"


@pytest.mark.asyncio
async def test_introspection_results_are_cached_when_token_cache_enabled(http_client, qdrant_app):
    """Control: the same flow with the cache enabled does reuse the introspection result"""
    idp = FakeIdP()
    with (
        patch("fastmcp.server.auth.providers.introspection.httpx2.AsyncClient", fake_async_client(idp)),
        patch.object(settings, "TOKEN_CACHE_ENABLED", True),
    ):
        qdrant_app.auth = build_introspection_verifier(idp, cache_enabled=True)
        qdrant_app.token_cache = None  # isolate the verifier's own cache
        headers = bearer("opaque-token")

        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200
        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200

    assert idp.calls == 1


@pytest.mark.asyncio
async def test_a_revoked_introspected_token_is_refused_once_the_one_ttl_has_passed(http_client, qdrant_app):
    """With ``main.lifespan`` the verifier's cache is the only cache of this mode (no REST ``TokenCache`` on top),
    so the delay before a revocation is seen is one TTL, not two."""
    idp = FakeIdP()
    with (
        patch("fastmcp.server.auth.providers.introspection.httpx2.AsyncClient", fake_async_client(idp)),
        patch.object(settings, "TOKEN_CACHE_ENABLED", True),
    ):
        qdrant_app.auth = build_introspection_verifier(idp, cache_enabled=True, ttl_seconds=1)
        qdrant_app.token_cache = None
        headers = bearer("opaque-token")

        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200
        idp.active = False  # revoked at the IdP
        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 200  # still within the TTL

        await asyncio.sleep(1.2)

        assert (await http_client.get("/api/v1/memories", headers=headers)).status_code == 401


# ============================================
# TOKEN_CACHE_MAX_SIZE is 0
# ============================================


@pytest.mark.asyncio
async def test_zero_max_size_cache_does_not_break_authenticated_requests(http_client, jwt_app, jwt_keys):
    jwt_app.token_cache = TokenCache(ttl_seconds=300, max_size=0)
    headers = bearer(mint(jwt_keys, "zero-size-user", name="Zero", email="z@example.com"))

    with patch.object(settings, "TOKEN_CACHE_ENABLED", True):
        first = await http_client.get("/api/v1/memories", headers=headers)
        second = await http_client.get("/api/v1/memories", headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert jwt_app.token_cache.stats["size"] == 0


# ============================================
# Non-string identity claims
# ============================================


@pytest.mark.asyncio
async def test_a_signed_token_with_a_numeric_sub_is_refused_by_the_verifier(http_client, jwt_app, jwt_keys, raw_qdrant):
    # FastMCP 4 builds its access token with `subject: str`, so a `sub` that is not a string (RFC 7519 says it is one) never gets as
    # far as the tenant code, which still reads a numeric `sub` when a claims dict holds one (tests/integration/test_auth.py).
    headers = bearer(mint(jwt_keys, 12345))

    response = await http_client.post("/api/v1/memories", headers=headers, json=MEMORY)

    assert response.status_code == 401, response.text
    assert await stored_for(raw_qdrant, "12345") == 0


@pytest.mark.asyncio
async def test_tenant_claim_in_a_signed_token_names_the_tenant(http_client, jwt_app, jwt_keys, raw_qdrant):
    headers = bearer(mint(jwt_keys, "user-1", tenant_id="globex", tenant="ignored"))

    response = await http_client.post("/api/v1/memories", headers=headers, json=MEMORY)

    assert response.status_code in (200, 201), response.text
    assert [await stored_for(raw_qdrant, name) for name in ("globex", "ignored", "user-1")] == [1, 0, 0]


@pytest.mark.asyncio
async def test_a_token_naming_no_tenant_is_rejected(http_client, jwt_app, jwt_keys):
    token = jwt_keys.create_token(
        subject="", issuer=ISSUER, audience=AUDIENCE, additional_claims={"sub": ""},
    )

    response = await http_client.get("/api/v1/memories", headers=bearer(token))

    assert response.status_code == 401
    assert "no 'tenant_id', 'tenant' or 'sub' claim" in response.json()["error"]


@pytest.mark.asyncio
async def test_a_token_with_a_wrong_signature_is_rejected(http_client, jwt_app):
    other_keys = RSAKeyPair.generate()

    response = await http_client.get(
        "/api/v1/memories", headers=bearer(mint(other_keys, "intruder")),
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_a_token_for_another_audience_is_rejected(http_client, jwt_app, jwt_keys):
    token = jwt_keys.create_token(subject="user-1", issuer=ISSUER, audience="someone-else")

    response = await http_client.get("/api/v1/memories", headers=bearer(token))

    assert response.status_code == 401
