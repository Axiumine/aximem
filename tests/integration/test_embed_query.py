# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""``embed_query``, the query side of every embeddings adapter: until a model has a prefix it is the stored text's vector."""
import json

import httpx
import pytest
from pydantic import SecretStr

from app.config.settings import Settings, settings
from app.repositories.embeddings.gateway_adapter import GatewayEmbeddingsAdapter
from tests.embedding_doubles import DelegatingEmbedder
from tests.embedding_provider_server import (
    PROVIDERS,
    FakeEmbeddingProvider,
    adapter_for,
)

WIDTH = 4
VECTOR = [0.5, -0.25, 1.0, 0.0]


@pytest.fixture(autouse=True)
def narrow(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", WIDTH)


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_remote_provider_embeds_a_query_as_it_embeds_a_stored_text(provider, monkeypatch):
    with FakeEmbeddingProvider(VECTOR) as server:
        adapter = adapter_for(provider, server, monkeypatch)

        query = await adapter.embed_query("what is stored")
        stored = await adapter.generate_embedding("what is stored")

    assert query == stored == VECTOR
    assert len(server.requests) == 2
    assert server.requests[0][1] == server.requests[1][1]


async def test_the_gateway_embeds_a_query_as_it_embeds_a_stored_text(monkeypatch):
    for name, value in {
        "GATEWAY_URL": "https://gateway.example.test", "GATEWAY_PATH": "/api/v1/embeddings",
        "GATEWAY_TOKEN": SecretStr("tok"), "GATEWAY_BACKEND": "local", "GATEWAY_MODEL": "embed-small",
        "GATEWAY_AGENT_ID": "aximem", "GATEWAY_METADATA": "{}", "EMBEDDING_REQUEST_TIMEOUT_SECONDS": 5.0,
    }.items():
        monkeypatch.setattr(settings, name, value)
    inputs = []

    def answer(request: httpx.Request) -> httpx.Response:
        inputs.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={
            "request_id": "r", "backend": "local", "model": "embed-small", "dimensions": WIDTH,
            "embeddings": [VECTOR], "usage": {"input_texts": 1},
        })

    adapter = GatewayEmbeddingsAdapter(transport=httpx.MockTransport(answer))

    assert await adapter.embed_query("hello") == VECTOR
    assert inputs == [["hello"]]


async def test_the_shared_test_embedder_embeds_a_query_through_its_own_document_call():
    class Marked(DelegatingEmbedder):
        async def generate_embedding(self, text: str) -> list[float]:
            return [float(len(text))]

    assert await Marked(real=None).embed_query("abc") == [3.0]


async def test_the_local_embedder_embeds_a_query_as_it_embeds_a_stored_text(tensorrt_embedder):
    query = await tensorrt_embedder.embed_query("the invoice of March")
    stored = await tensorrt_embedder.generate_embedding("the invoice of March")

    assert query == stored


def test_the_new_model_settings_keep_todays_behaviour():
    defaults = Settings(_env_file=None)

    assert defaults.EMBEDDING_POOLING == ""
    assert defaults.EMBEDDING_QUERY_PREFIX == ""
    assert defaults.EMBEDDING_DOCUMENT_PREFIX == ""
    assert defaults.MODEL_WINDOW_CAP == 512


@pytest.mark.parametrize(("given", "kept"), [("", ""), ("  ", ""), ("cls", "cls"), (" MEAN ", "mean")])
def test_the_pooling_setting_is_blank_cls_or_mean_in_any_case(given, kept):
    assert kept == Settings(_env_file=None, EMBEDDING_POOLING=given).EMBEDDING_POOLING


def test_an_unknown_pooling_setting_is_refused_without_repeating_it():
    with pytest.raises(ValueError, match=r"Unsupported EMBEDDING_POOLING setting\. Must be one of: , cls, mean") as caught:
        Settings(_env_file=None, EMBEDDING_POOLING="lasttoken")

    assert "lasttoken" not in str(caught.value)


@pytest.mark.parametrize("window", [0, 7])
def test_a_model_window_cap_below_eight_is_refused(window):
    with pytest.raises(ValueError, match="MODEL_WINDOW_CAP"):
        Settings(_env_file=None, MODEL_WINDOW_CAP=window)
