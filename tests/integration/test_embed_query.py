# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""``embed_query``, the query side of every embeddings adapter, and the prefixes the remote adapters write before a text.

A search embeds its query with ``embed_query``; a stored text goes through ``generate_embedding`` and
``generate_embeddings``. ``EMBEDDING_QUERY_PREFIX`` is written before the one, ``EMBEDDING_DOCUMENT_PREFIX`` before the
other, for every remote provider (an Ollama ``nomic-embed-text`` expects ``search_query: `` and ``search_document: ``);
both blank, the text is sent as it is, and the request is the one of before the prefixes existed.
"""
import copy
import json

import httpx
import pytest
from pydantic import SecretStr

from app.config.settings import Settings, settings
from app.protocols.embedding_protocol import EMBEDDING_BATCH_LIMIT
from app.repositories.embeddings.gateway_adapter import GatewayEmbeddingsAdapter
from tests.embedding_doubles import DelegatingEmbedder
from tests.embedding_provider_server import (
    PROVIDERS,
    FakeEmbeddingProvider,
    adapter_for,
)

WIDTH = 4
VECTOR = [0.5, -0.25, 1.0, 0.0]
QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "
# What an operator may set: nothing, one side only (the other is then sent as it is), or both
PREFIXES = [("", ""), (QUERY_PREFIX, ""), ("", DOCUMENT_PREFIX), (QUERY_PREFIX, DOCUMENT_PREFIX)]
GATEWAY_FIELDS = {
    "GATEWAY_URL": "https://gateway.example.test", "GATEWAY_PATH": "/api/v1/embeddings",
    "GATEWAY_TOKEN": SecretStr("tok"), "GATEWAY_BACKEND": "local", "GATEWAY_MODEL": "embed-small",
    "GATEWAY_AGENT_ID": "aximem", "GATEWAY_METADATA": "{}", "EMBEDDING_REQUEST_TIMEOUT_SECONDS": 5.0,
}


@pytest.fixture(autouse=True)
def narrow(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", WIDTH)


def prefixed(monkeypatch, query: str, document: str) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", query)
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", document)


def text_of(request: tuple[str, dict]) -> str:
    """The one text a request to a remote provider carries, wherever its API puts it."""
    body = request[1]
    if "requests" in body:  # Google
        [only] = body["requests"]
        [part] = only["content"]["parts"]
        return part["text"]
    return body["input"] if isinstance(body["input"], str) else body["input"][0]  # Ollama, OpenAI and Azure OpenAI


def with_text(request: tuple[str, dict], text: str) -> tuple[str, dict]:
    """The request with ``text`` in the place of the text it carries; the path and every other field stay."""
    path, body = copy.deepcopy(request)
    if "requests" in body:
        body["requests"][0]["content"]["parts"][0]["text"] = text
    elif isinstance(body["input"], str):
        body["input"] = text
    else:
        body["input"] = [text]
    return path, body


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_remote_provider_embeds_a_query_as_it_embeds_a_stored_text_while_both_prefixes_are_blank(provider, monkeypatch):
    with FakeEmbeddingProvider(VECTOR) as server:
        adapter = adapter_for(provider, server, monkeypatch)

        query = await adapter.embed_query("what is stored")
        stored = await adapter.generate_embedding("what is stored")

    assert query == stored == VECTOR
    assert [text_of(request) for request in server.requests] == ["what is stored", "what is stored"]
    assert server.requests[0] == server.requests[1]


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(("query_prefix", "document_prefix"), PREFIXES)
async def test_a_remote_provider_writes_the_query_prefix_before_a_query_and_the_document_prefix_before_a_stored_text(
    provider, query_prefix, document_prefix, monkeypatch,
):
    with FakeEmbeddingProvider(VECTOR) as server:
        adapter = adapter_for(provider, server, monkeypatch)
        await adapter.embed_query("anything")  # the request of today, before a prefix is set
        plain = server.requests.pop()
        prefixed(monkeypatch, query_prefix, document_prefix)

        query = await adapter.embed_query("the invoice of March")
        stored = await adapter.generate_embedding("the invoice of March")

    assert query == stored == VECTOR
    assert [text_of(request) for request in server.requests] == [
        query_prefix + "the invoice of March", document_prefix + "the invoice of March",
    ]
    assert [with_text(request, "=") for request in server.requests] == [with_text(plain, "=")] * 2


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_remote_provider_writes_the_document_prefix_once_before_each_text_of_a_batch_in_the_order_given(provider, monkeypatch):
    prefixed(monkeypatch, QUERY_PREFIX, DOCUMENT_PREFIX)
    with FakeEmbeddingProvider(VECTOR) as server:
        adapter = adapter_for(provider, server, monkeypatch)

        vectors = await adapter.generate_embeddings(["first", "second", ""])

    assert vectors == [VECTOR, VECTOR, VECTOR]
    assert [text_of(request) for request in server.requests] == [DOCUMENT_PREFIX + "first", DOCUMENT_PREFIX + "second", DOCUMENT_PREFIX]


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a_remote_provider_sends_no_request_for_an_empty_batch(provider, monkeypatch):
    prefixed(monkeypatch, QUERY_PREFIX, DOCUMENT_PREFIX)
    with FakeEmbeddingProvider(VECTOR) as server:
        adapter = adapter_for(provider, server, monkeypatch)

        assert await adapter.generate_embeddings([]) == []

    assert server.requests == []


@pytest.fixture
def gateway(monkeypatch):
    """The gateway adapter on a transport that answers one vector per text and writes down the ``input`` of each request."""
    for name, value in GATEWAY_FIELDS.items():
        monkeypatch.setattr(settings, name, value)
    sent: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(200, json={
            "request_id": "r", "backend": "local", "model": "embed-small", "dimensions": WIDTH,
            "embeddings": [VECTOR] * len(body["input"]), "usage": {"input_texts": len(body["input"])},
        })

    return GatewayEmbeddingsAdapter(transport=httpx.MockTransport(answer)), sent


async def test_the_gateway_embeds_a_query_as_it_embeds_a_stored_text_while_both_prefixes_are_blank(gateway):
    adapter, sent = gateway

    assert await adapter.embed_query("hello") == VECTOR
    assert await adapter.generate_embedding("hello") == VECTOR

    assert [body["input"] for body in sent] == [["hello"], ["hello"]]


@pytest.mark.parametrize(("query_prefix", "document_prefix"), PREFIXES)
async def test_the_gateway_writes_the_query_prefix_before_a_query_and_the_document_prefix_before_a_stored_text(
    gateway, monkeypatch, query_prefix, document_prefix,
):
    adapter, sent = gateway
    await adapter.embed_query("anything")  # the request of today, before a prefix is set
    plain = sent.pop()
    prefixed(monkeypatch, query_prefix, document_prefix)

    assert await adapter.embed_query("the invoice of March") == VECTOR
    assert await adapter.generate_embedding("the invoice of March") == VECTOR
    assert await adapter.generate_embeddings(["first", "second"]) == [VECTOR, VECTOR]

    assert [body["input"] for body in sent] == [
        [query_prefix + "the invoice of March"],
        [document_prefix + "the invoice of March"],
        [document_prefix + "first", document_prefix + "second"],
    ]
    for body in sent:  # every other field is the one of the request before the prefixes
        assert {name: value for name, value in body.items() if name not in {"input", "request_id"}} == {
            name: value for name, value in plain.items() if name not in {"input", "request_id"}
        }


async def test_the_gateway_writes_the_document_prefix_before_every_text_of_every_chunk(gateway, monkeypatch):
    adapter, sent = gateway
    prefixed(monkeypatch, QUERY_PREFIX, DOCUMENT_PREFIX)
    texts = [f"text {number}" for number in range(EMBEDDING_BATCH_LIMIT + 1)]

    assert len(await adapter.generate_embeddings(texts)) == len(texts)

    assert [len(body["input"]) for body in sent] == [EMBEDDING_BATCH_LIMIT, 1]
    assert [text for body in sent for text in body["input"]] == [DOCUMENT_PREFIX + text for text in texts]


async def test_the_gateway_sends_no_request_for_an_empty_batch(gateway, monkeypatch):
    adapter, sent = gateway
    prefixed(monkeypatch, QUERY_PREFIX, DOCUMENT_PREFIX)

    assert await adapter.generate_embeddings([]) == []

    assert sent == []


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
