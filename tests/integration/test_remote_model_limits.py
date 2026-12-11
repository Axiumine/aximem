# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A remote embedder or reranker is counted like a local one when the server holds its tokenizer.

A remote model tokenizes on its own side, so the server had no token limit to enforce for it and a note that the
model cut was stored all the same. Now the tokenizer is held when one exists: tiktoken for the OpenAI and Azure
OpenAI embedding models (``cl100k_base``, 8191 tokens), and a ``tokenizer.json`` that ``EMBEDDING_TOKENIZER`` or
``RERANKING_TOKENIZER`` names for any other model (Ollama, a gateway, Google, the HTTP rerank service), with
``EMBEDDING_WINDOW`` and ``RERANKING_WINDOW`` for the number of tokens it reads. With none the behaviour is the one
before: no token limit for that model, and the start-up line says so. The adapters are the real ones (the SDK
clients of the providers talk to a stand-in on a loopback port); the tokenizers are the real files of the models the
tests already fetch.
"""
import logging
import re
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import tiktoken
from pydantic import ValidationError

from app.config.settings import Settings, settings
from app.exceptions import MemoryTooLongError, TokenizerUnavailableError
from app.models.memory_models import MemoryCreate
from app.protocols.embedding_protocol import TextWindow
from app.repositories.embeddings import remote_window
from app.repositories.embeddings.gateway_adapter import GatewayEmbeddingsAdapter
from app.repositories.embeddings.remote_window import (
    TIKTOKEN_WINDOW,
    RemotePairWindow,
    RemoteTextWindow,
    hold_tokenizer,
    remote_pair_window,
    remote_text_window,
    text_window_of,
)
from app.repositories.embeddings.reranker_adapter import (
    HttpRerankAdapter,
    PairWindow,
    pair_window_of,
)
from app.repositories.embeddings.tensorrt_model import (
    counting_tokenizer,
    fetch_model,
    load_tokenizer,
)
from app.utils import token_counter as token_counter_module
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import EMBEDDER, RERANKER, MemorySizeLimit
from tests import embedding_provider_server as provider_server
from tests.embedding_provider_server import FakeEmbeddingProvider, adapter_for
from tests.token_limit_support import memory_with_tokens

OPENAI_MODEL = "text-embedding-3-small"
GATEWAY_FIELDS = {
    "GATEWAY_URL": "https://gateway.example.test", "GATEWAY_BACKEND": "local", "GATEWAY_MODEL": "embed-small",
    "GATEWAY_AGENT_ID": "aximem", "GATEWAY_PATH": "/api/v1/embeddings", "GATEWAY_METADATA": "{}",
}


@pytest.fixture(scope="module")
def bge_tokenizer() -> Path:
    """The tokenizer file of the default embedder (BERT WordPiece: two special tokens around a text, three around a pair)."""
    return fetch_model(settings.EMBEDDING_MODEL, settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL").tokenizer


@pytest.fixture(scope="module")
def minilm_tokenizer() -> Path:
    """The tokenizer file of the default reranker."""
    return fetch_model(settings.RERANKING_MODEL, settings.RERANKING_MODEL_DIR, "RERANKING_MODEL").tokenizer


@pytest.fixture(scope="module")
def bge_counter(bge_tokenizer):
    """What counts the tokens of a text as the local embedder does: the tokenizer, never truncating."""
    counter = counting_tokenizer(load_tokenizer(bge_tokenizer)[0])
    return lambda text: len(counter.encode(text, add_special_tokens=False).ids)


@pytest.fixture
def stand_in():
    """The far end of a remote embedding provider."""
    with FakeEmbeddingProvider([0.25] * settings.EMBEDDING_DIMENSIONS) as provider:
        yield provider


def a_memory(counter: TextWindow, tokens: int, reads=build_embedding_text, **kwargs) -> MemoryCreate:
    """A memory whose text that ``reads`` gives has exactly ``tokens`` tokens counted by ``counter``, whatever its characters."""
    return memory_with_tokens(counter, tokens, reads, unvalidated=True, **kwargs)


# ---- The tokenizer the server holds ---------------------------------------------------------------------------------------
def test_a_blank_setting_asks_tiktoken_for_the_encoding_of_an_openai_model():
    held = hold_tokenizer("EMBEDDING_TOKENIZER", "", (OPENAI_MODEL,))

    assert held is not None
    assert (held.single_special, held.pair_special, held.window, held.source) == (0, 0, 8191, "tiktoken cl100k_base")
    assert TIKTOKEN_WINDOW == 8191
    encoding = tiktoken.get_encoding("cl100k_base")
    texts = ["hello world", "", "passage: ünïcode 你好", "<|endoftext|> is only text here", "db ok go " * 40]
    assert held.count(texts) == [len(encoding.encode(text, disallowed_special=())) for text in texts]
    assert held.count(["<|endoftext|>"])[0] > 1  # a special-token literal in a memory is counted as text, not refused


@pytest.mark.parametrize("models", [(), ("BAAI/bge-small-en-v1.5",), ("my-deployment", "nomic-embed-text")])
def test_a_blank_setting_holds_no_tokenizer_for_a_model_that_tiktoken_does_not_know(models):
    assert hold_tokenizer("EMBEDDING_TOKENIZER", "", models) is None
    assert hold_tokenizer("EMBEDDING_TOKENIZER", "  \t", models) is None  # blank is blank


def test_the_first_model_that_tiktoken_knows_decides_the_encoding():
    held = hold_tokenizer("EMBEDDING_TOKENIZER", "", ("my-deployment", "text-embedding-ada-002", "gpt2"))

    assert held is not None
    assert held.source == "tiktoken cl100k_base"  # gpt2 comes after: it would have been another encoding


def test_a_setting_that_names_a_tiktoken_encoding_holds_it_whatever_the_model():
    held = hold_tokenizer("EMBEDDING_TOKENIZER", " cl100k_base ", ("BAAI/bge-small-en-v1.5",))

    assert held is not None
    assert (held.source, held.window) == ("tiktoken cl100k_base", 8191)


def test_a_setting_that_names_a_tokenizer_file_holds_it_and_counts_as_the_local_model_does(bge_tokenizer, bge_counter):
    held = hold_tokenizer("EMBEDDING_TOKENIZER", str(bge_tokenizer), ("text-embedding-3-small",))

    assert held is not None
    assert (held.single_special, held.pair_special, held.window) == (2, 3, 512)
    assert held.source == "tokenizer file tokenizer.json"
    texts = ["The cat sat on the mat.", "x", "", "passage: Quarterly revenue grew 12 percent. " * 300]  # the last one is far over 512
    assert held.count(texts) == [bge_counter(text) for text in texts]
    assert held.count(["word " * 600]) == [600]  # counted in full: the file's own truncation, if it had one, is off


def test_a_tokenizer_file_is_found_through_the_home_directory(bge_tokenizer, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "tokenizer.json").write_bytes(bge_tokenizer.read_bytes())

    held = hold_tokenizer("EMBEDDING_TOKENIZER", "~/tokenizer.json")

    assert held is not None
    assert held.count(["alpha beta"]) == [2]


@pytest.mark.parametrize("setting", ["EMBEDDING_TOKENIZER", "RERANKING_TOKENIZER"])
def test_a_setting_that_names_neither_an_encoding_nor_a_file_that_exists_is_refused_by_name(tmp_path, setting):
    missing = tmp_path / "nowhere.json"

    with pytest.raises(ValueError, match=re.escape(f"{setting} names {str(missing)!r}, which is not a tokenizer.json file that exists")):
        hold_tokenizer(setting, str(missing))
    with pytest.raises(ValueError, match=r"which is not a tokenizer\.json file that exists"):
        hold_tokenizer(setting, str(tmp_path))  # a directory is not a file
    with pytest.raises(ValueError, match=r"^EMBEDDING_TOKENIZER names 'cl100k',"):
        hold_tokenizer("EMBEDDING_TOKENIZER", "cl100k")  # a name that is no encoding is a path that does not exist


def test_a_tokenizer_file_that_cannot_be_parsed_is_refused_naming_the_setting_and_the_file(tmp_path):
    broken = tmp_path / "tokenizer.json"
    broken.write_text('{"not": "a tokenizer"}')

    with pytest.raises(ValueError, match=f"^RERANKING_TOKENIZER names {str(broken)!r}, which cannot be parsed as a tokenizer") as refused:
        hold_tokenizer("RERANKING_TOKENIZER", str(broken))

    assert isinstance(refused.value.__cause__, Exception)
    assert str(refused.value).endswith(f"({type(refused.value.__cause__).__name__}: {refused.value.__cause__})")  # the cause, named


def test_the_data_of_a_tiktoken_encoding_is_loaded_within_the_start_up_limit(monkeypatch):
    asked = []
    monkeypatch.setattr(settings, "TIKTOKEN_LOAD_TIMEOUT_SECONDS", 7.5)

    def load(name, timeout):
        asked.append((name, timeout))
        return tiktoken.get_encoding(name)

    monkeypatch.setattr(remote_window, "load_named_encoding", load)

    hold_tokenizer("EMBEDDING_TOKENIZER", "cl100k_base")

    assert asked == [("cl100k_base", 7.5)]


def test_an_encoding_whose_data_cannot_be_loaded_ends_the_start_with_the_one_line_that_says_what_to_do(monkeypatch):
    def broken(name):
        raise OSError("no route to host")

    monkeypatch.setattr(tiktoken, "get_encoding", broken)

    with pytest.raises(TokenizerUnavailableError) as refused:
        token_counter_module.load_named_encoding("cl100k_base", 5)

    assert str(refused.value).startswith("the tiktoken encoding 'cl100k_base' cannot be loaded (OSError): ")
    assert "TIKTOKEN_CACHE_DIR" in str(refused.value)
    assert isinstance(refused.value.__cause__, OSError)


def test_an_encoding_that_never_loads_is_given_up_after_the_limit(monkeypatch):
    import threading

    stop = threading.Event()
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: stop.wait(30))  # a download that hangs

    try:
        with pytest.raises(TokenizerUnavailableError) as refused:
            token_counter_module.load_named_encoding("cl100k_base", 0.2)
    finally:
        stop.set()

    assert str(refused.value).startswith(
        "the tiktoken encoding 'cl100k_base' cannot be loaded (no answer within 0.2 seconds, the limit is TIKTOKEN_LOAD_TIMEOUT_SECONDS): ",
    )


# ---- The window the settings give ------------------------------------------------------------------------------------------
def test_an_embedder_reads_8191_tokens_with_a_tiktoken_encoding_and_512_with_a_tokenizer_file_unless_a_setting_says_otherwise(
    bge_tokenizer, monkeypatch,
):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", "cl100k_base")
    assert remote_text_window((), "m").profile.window == 8191
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    assert remote_text_window((), "m").profile.window == 512
    monkeypatch.setattr(settings, "EMBEDDING_WINDOW", 2048)
    assert remote_text_window((), "m").profile.window == 2048
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", "cl100k_base")
    assert remote_text_window((), "m").profile.window == 2048  # the setting wins over what the tokenizer's kind gives


def test_a_remote_reranker_reads_512_tokens_unless_the_setting_says_otherwise(minilm_tokenizer, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", "cl100k_base")
    assert remote_pair_window().window == 512  # a rerank service is not an OpenAI model: tiktoken's 8191 is not its window
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", str(minilm_tokenizer))
    held = remote_pair_window()
    assert (held.window, held.pair_special_tokens) == (512, 3)
    monkeypatch.setattr(settings, "RERANKING_WINDOW", 8192)
    assert remote_pair_window().window == 8192


def test_no_tokenizer_named_holds_no_window():
    assert remote_text_window((), "bge") is None
    assert remote_pair_window() is None
    assert remote_text_window(("text-embedding-3-small",), "text-embedding-3-small") is not None  # tiktoken knows this one


def test_the_window_logs_what_counts_it_and_how_much_it_reads(bge_tokenizer, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="app.repositories.embeddings.remote_window")
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", "cl100k_base")
    monkeypatch.setattr(settings, "RERANKING_WINDOW", 4096)

    remote_text_window((), "m")
    remote_pair_window()

    assert [record.getMessage() for record in caplog.records] == [
        "remote embedder counted with tokenizer file tokenizer.json, reads 512 tokens",
        "remote reranker counted with tiktoken cl100k_base, reads 4096 tokens",
    ]


def test_the_profile_of_a_remote_embedder_follows_the_prefix_settings_as_the_adapter_reads_them(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", "cl100k_base")
    window = remote_text_window((), "embed-small")
    assert isinstance(window, RemoteTextWindow)
    assert (window.profile.repository, window.profile.query_prefix, window.profile.document_prefix) == ("embed-small", "", "")

    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "query: ")
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")

    assert (window.profile.query_prefix, window.profile.document_prefix) == ("query: ", "passage: ")
    assert window.text_special_tokens == 0
    assert window.count_tokens(["hello world"]) == [2]
    assert isinstance(window, TextWindow)


@pytest.mark.parametrize(("name", "value", "kept"), [
    ("EMBEDDING_WINDOW", "", None), ("EMBEDDING_WINDOW", " ", None), ("EMBEDDING_WINDOW", "8191", 8191), ("EMBEDDING_WINDOW", "8", 8),
    ("RERANKING_WINDOW", "", None), ("RERANKING_WINDOW", "512", 512),
])
def test_a_window_setting_is_a_number_of_at_least_8_and_a_blank_line_means_not_set(name, value, kept):
    assert getattr(Settings(_env_file=None, **{name: value}), name) == kept


@pytest.mark.parametrize("name", ["EMBEDDING_WINDOW", "RERANKING_WINDOW"])
def test_a_window_that_cannot_hold_a_text_is_refused(name):
    for value in ("7", "0", "-1", "wide"):
        with pytest.raises(ValidationError, match=name):
            Settings(_env_file=None, **{name: value})


def test_the_tokenizer_settings_are_blank_by_default():
    assert (Settings(_env_file=None).EMBEDDING_TOKENIZER, Settings(_env_file=None).RERANKING_TOKENIZER) == ("", "")
    assert (Settings(_env_file=None).EMBEDDING_WINDOW, Settings(_env_file=None).RERANKING_WINDOW) == (None, None)


# ---- The adapters hold their tokenizer, or none --------------------------------------------------------------------------
def test_the_openai_adapter_holds_tiktoken_for_an_openai_model_and_nothing_for_another(stand_in, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", OPENAI_MODEL)
    counted = adapter_for("OpenAI", stand_in, monkeypatch)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    other = adapter_for("OpenAI", stand_in, monkeypatch)  # an OpenAI-compatible server with a model of its own

    assert text_window_of(counted) is counted.text_window
    assert counted.text_window.profile.window == 8191
    assert counted.text_window.profile.repository == OPENAI_MODEL
    assert other.text_window is None
    assert text_window_of(other) is None


def test_the_azure_adapter_asks_tiktoken_for_the_model_and_then_for_the_deployment(stand_in, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    by_deployment = adapter_for("Azure", stand_in, monkeypatch)  # the deployment is called text-embedding-ada-002
    monkeypatch.setitem(provider_server.AZURE_FIELDS, "AZURE_DEPLOYMENT", "prod-embeddings")
    unknown = adapter_for("Azure", stand_in, monkeypatch)
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", "text-embedding-3-large")
    by_model = adapter_for("Azure", stand_in, monkeypatch)  # renamed deployment: EMBEDDING_MODEL says which model it is

    assert by_deployment.text_window.profile.window == 8191
    assert by_deployment.text_window.profile.repository == "text-embedding-ada-002"
    assert unknown.text_window is None
    assert by_model.text_window.profile.window == 8191
    assert by_model.text_window.profile.repository == "prod-embeddings"


@pytest.mark.parametrize("provider", ["Google", "Ollama"])
def test_google_and_ollama_hold_a_tokenizer_only_when_the_operator_names_one(provider, stand_in, bge_tokenizer, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", OPENAI_MODEL)  # a name tiktoken knows: it is not asked for these providers
    unnamed = adapter_for(provider, stand_in, monkeypatch)
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    named = adapter_for(provider, stand_in, monkeypatch)

    assert unnamed.text_window is None
    assert (named.text_window.profile.window, named.text_window.text_special_tokens) == (512, 2)
    assert named.text_window.profile.repository == OPENAI_MODEL == named.model  # the profile names the model it counts for


def test_the_gateway_holds_a_tokenizer_only_when_the_operator_names_one(bge_tokenizer, monkeypatch):
    for name, value in GATEWAY_FIELDS.items():
        monkeypatch.setattr(settings, name, value)
    monkeypatch.setattr(settings, "GATEWAY_MODEL", OPENAI_MODEL)  # not asked of tiktoken: the model behind a gateway is its own
    unnamed = GatewayEmbeddingsAdapter(transport=httpx.MockTransport(lambda request: httpx.Response(500)))
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    monkeypatch.setattr(settings, "EMBEDDING_WINDOW", 256)
    named = GatewayEmbeddingsAdapter(transport=httpx.MockTransport(lambda request: httpx.Response(500)))

    assert unnamed.text_window is None
    assert (named.text_window.profile.window, named.text_window.profile.repository) == (256, OPENAI_MODEL)


def test_the_http_reranker_holds_a_tokenizer_only_when_the_operator_names_one(minilm_tokenizer, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")
    unnamed = HttpRerankAdapter()
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", str(minilm_tokenizer))
    named = HttpRerankAdapter()

    assert unnamed.pair_window is None
    assert pair_window_of(unnamed) is None
    assert isinstance(named.pair_window, RemotePairWindow)
    assert pair_window_of(named) is named.pair_window
    assert isinstance(named.pair_window, PairWindow)
    assert (named.pair_window.window, named.pair_window.pair_special_tokens) == (512, 3)


def test_a_bad_tokenizer_setting_stops_the_adapter_that_would_use_it(stand_in, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(tmp_path / "nowhere.json"))
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")

    with pytest.raises(ValueError, match=r"^EMBEDDING_TOKENIZER names "):
        adapter_for("Ollama", stand_in, monkeypatch)
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", str(tmp_path / "nowhere.json"))
    with pytest.raises(ValueError, match=r"^RERANKING_TOKENIZER names "):
        HttpRerankAdapter()


def test_an_object_that_is_no_adapter_has_no_window():
    assert text_window_of(object()) is None
    assert pair_window_of(object()) is None
    assert pair_window_of(None) is None


# ---- The size check of a remote model --------------------------------------------------------------------------------------
async def test_a_memory_of_a_remote_embedder_is_held_to_its_tokenizer_and_its_window(
    isolated_stack, stand_in, bge_tokenizer, monkeypatch,
):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    embedder = adapter_for("Ollama", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder)
    fits = a_memory(embedder.text_window, 510)
    over = a_memory(embedder.text_window, 511)

    stored = await repo.create_memory(uuid4(), fits)
    with pytest.raises(MemoryTooLongError) as refused:
        await repo.create_memory(uuid4(), over)

    assert repo.size_limit() == MemorySizeLimit(embedder=510)  # 512 - 2 special tokens, and no reranker to leave unnamed
    assert repo.size_limit().decisive == (EMBEDDER, 510)
    assert stored.content == fits.content
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (511, 510, EMBEDDER)
    assert len(stand_in.requests) == 1  # the memory over the limit was refused before anything was sent


@pytest.mark.parametrize(("window", "prefix", "limit"), [
    (512, "", 510), (256, "", 254), (512, "passage: ", 508), (2048, "search_document: ", 2042), (384, "  passage:  ", 380),
])
async def test_the_limit_of_a_remote_embedder_is_its_window_less_the_special_tokens_and_the_prefix(
    isolated_stack, stand_in, bge_tokenizer, bge_counter, monkeypatch, window, prefix, limit,
):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    monkeypatch.setattr(settings, "EMBEDDING_WINDOW", window)
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", prefix)
    embedder = adapter_for("Ollama", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder)

    repo._ensure_fits(a_memory(embedder.text_window, limit))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(embedder.text_window, limit + 1))

    assert repo.size_limit().embedder == limit == window - 2 - bge_counter(prefix.strip())
    assert (refused.value.tokens, refused.value.limit) == (limit + 1, limit)


async def test_an_openai_model_reads_8191_tokens_and_a_memory_over_that_is_refused(isolated_stack, stand_in, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", OPENAI_MODEL)
    embedder = adapter_for("OpenAI", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder)

    repo._ensure_fits(a_memory(embedder.text_window, 8191))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(embedder.text_window, 8192))

    assert repo.size_limit() == MemorySizeLimit(embedder=8191)  # tiktoken adds no special token
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (8192, 8191, EMBEDDER)
    assert str(refused.value).startswith("This memory is 8192 tokens counted with the embedder's tokenizer, the limit is 8191:")


async def test_the_space_that_ends_a_prefix_is_not_a_token_the_text_pays_for(isolated_stack, stand_in, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_MODEL", OPENAI_MODEL)
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "passage: ")
    embedder = adapter_for("OpenAI", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder)
    encoding = tiktoken.get_encoding("cl100k_base")

    assert len(encoding.encode("passage: ")) == 4  # counted alone, the trailing space is a token
    assert len(encoding.encode("passage: hello")) - len(encoding.encode("hello")) == 3  # in front of a word it joins the word
    assert repo.size_limit().embedder == 8191 - 3

    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", " passage: ")  # a space before the prefix is written: it counts
    assert len(encoding.encode(" passage: hello")) - len(encoding.encode("hello")) == 2
    assert repo.size_limit().embedder == 8191 - 2

    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "   ")  # nothing but spaces writes no token that the text pays for
    assert repo.size_limit().embedder == 8191


async def test_a_prefix_that_leaves_no_room_for_a_memory_stops_the_server_and_says_why(
    isolated_stack, stand_in, bge_tokenizer, monkeypatch,
):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    monkeypatch.setattr(settings, "EMBEDDING_WINDOW", 8)
    embedder = adapter_for("Ollama", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder)

    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "a b c d e")  # 8 - 2 - 5 = 1: one token of memory still fits
    assert repo.size_limit().embedder == 1
    monkeypatch.setattr(settings, "EMBEDDING_DOCUMENT_PREFIX", "a b c d e f")  # 8 - 2 - 6 = 0

    with pytest.raises(ValueError, match="the embedder leaves no room for a memory") as refused:
        repo.size_limit()
    assert "is 0 tokens" in str(refused.value)
    assert "MEMORY_QUERY_RESERVED_TOKENS" in str(refused.value)


async def test_a_remote_reranker_with_a_tokenizer_holds_a_memory_to_its_window_less_the_query_and_a_pair(
    isolated_stack, stand_in, minilm_tokenizer, monkeypatch,
):
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", str(minilm_tokenizer))
    reranker = HttpRerankAdapter()
    repo = isolated_stack.memory_repository(adapter_for("Ollama", stand_in, monkeypatch), reranker)
    counter = reranker.pair_window

    repo._ensure_fits(a_memory(counter, 445, build_memory_text))  # 512 - 64 - 3
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(counter, 446, build_memory_text))

    assert repo.size_limit() == MemorySizeLimit(reranker=445, uncounted=(EMBEDDER,))
    assert repo.size_limit().decisive == (RERANKER, 445)
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (446, 445, RERANKER)


@pytest.mark.parametrize(("window", "reserve", "limit"), [(512, 64, 445), (8192, 64, 8125), (2048, 200, 1845), (4096, 0, 4093)])
async def test_the_limit_of_a_remote_reranker_follows_its_window_and_the_reserved_query(
    isolated_stack, stand_in, minilm_tokenizer, monkeypatch, window, reserve, limit,
):
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", str(minilm_tokenizer))
    monkeypatch.setattr(settings, "RERANKING_WINDOW", window)
    monkeypatch.setattr(settings, "MEMORY_QUERY_RESERVED_TOKENS", reserve)
    reranker = HttpRerankAdapter()
    repo = isolated_stack.memory_repository(adapter_for("Ollama", stand_in, monkeypatch), reranker)

    repo._ensure_fits(a_memory(reranker.pair_window, limit, build_memory_text))
    with pytest.raises(MemoryTooLongError) as refused:
        repo._ensure_fits(a_memory(reranker.pair_window, limit + 1, build_memory_text))

    assert repo.size_limit().reranker == limit == window - reserve - 3
    assert (refused.value.tokens, refused.value.limit) == (limit + 1, limit)


async def test_both_remote_models_counted_the_smaller_limit_decides_and_nothing_is_left_unnamed(
    isolated_stack, stand_in, bge_tokenizer, minilm_tokenizer, monkeypatch,
):
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")
    monkeypatch.setattr(settings, "RERANKING_TOKENIZER", str(minilm_tokenizer))
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    monkeypatch.setattr(settings, "EMBEDDING_WINDOW", 256)
    embedder = adapter_for("Ollama", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder, HttpRerankAdapter())

    limit = repo.size_limit()

    assert limit == MemorySizeLimit(embedder=254, reranker=445)  # the embedder reads 256 tokens: it leaves the least room
    assert limit.decisive == (EMBEDDER, 254)
    assert limit.startup_line() == "memory size limit: 254 tokens, counted with the embedder's tokenizer"


async def test_a_remote_embedder_the_server_can_count_has_its_queries_counted_too(isolated_stack, stand_in, bge_tokenizer, monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(bge_tokenizer))
    monkeypatch.setattr(settings, "EMBEDDING_QUERY_PREFIX", "query: ")
    monkeypatch.setattr(settings, "LEXICAL_SEARCH_ENABLED", False)
    repo = isolated_stack.memory_repository(adapter_for("Ollama", stand_in, monkeypatch))

    reading = repo._query_reading("word " * 700, "", None)

    assert (reading.query_tokens, reading.embedder_read) == (700, 508)  # 512 - 2 special tokens - the 2 tokens of "query:"


async def test_a_remote_model_with_no_tokenizer_named_keeps_today_s_behaviour_and_the_line_says_so(isolated_stack, stand_in, monkeypatch):
    monkeypatch.setattr(settings, "RERANKING_URL", "http://127.0.0.1:9/v1/rerank")
    embedder = adapter_for("Ollama", stand_in, monkeypatch)
    repo = isolated_stack.memory_repository(embedder, HttpRerankAdapter())
    long_memory = MemoryCreate(
        title="Remote", content="db ok go " * 200, context="No tokenizer here", keywords=["k"], tags=["t"], importance=5,
    )

    stored = await repo.create_memory(uuid4(), long_memory)

    assert (repo.token_counter, repo.pair_window) == (None, None)
    assert repo.size_views() == []
    assert repo.size_limit().decisive is None
    assert repo.size_limit().startup_line() == (
        "memory size limit: no token limit, only the character limits apply "
        "(the embedder is remote and has no tokenizer set: set EMBEDDING_TOKENIZER to count its tokens) "
        "(the reranker is remote and has no tokenizer set: set RERANKING_TOKENIZER to count its tokens)"
    )
    assert stored.content == long_memory.content
