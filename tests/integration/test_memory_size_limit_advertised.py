# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The number a client is told about the size of a memory is the number the server enforces, in every model setup.

The server finds out which tokenizers it holds once its models have loaded, computes the limit from them, logs one line that
says it, builds its instructions and the descriptions of ``create_memory`` and ``update_memory`` from it, and holds every save to
it. These tests start the real composition root (and the real lifespan) in each setup, read the number out of what a client is
told, and store a memory of exactly that size and one of one token more:

- the default models: the embedder bge-small and the reranker MiniLM (both BERT): 445 tokens, counted with the reranker's tokenizer
- an XLM-RoBERTa reranker (``BAAI/bge-reranker-base``): 444 tokens, counted with the reranker's tokenizer
- the embedder alone (reranking off): 510 tokens, counted with the embedder's tokenizer
- no tokenizer held (a remote embedder with none named, reranking off): no token limit, only the character limits apply
- a remote embedder whose tokenizer is named (``EMBEDDING_TOKENIZER``, reranking off): the limit of its window, counted with that tokenizer
"""
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
from fastmcp import Client

import main
from app.bootstrap import build_runtime, dispose_runtime
from app.config.settings import settings
from app.exceptions import MemoryTooLongError
from app.models.memory_models import MemoryCreate
from app.models.tenant_models import Tenant
from app.repositories.embeddings import tensorrt_model
from app.routes.mcp.instructions import server_instructions
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import EMBEDDER, MemorySizeLimit
from tests.conftest import XLM_ROBERTA_RERANKER
from tests.embedding_provider_server import FakeEmbeddingProvider, adapter_for
from tests.token_limit_support import TokenizerCounter, memory_with_tokens, words

STARTUP_LINE = re.compile(r"^memory size limit: ")


@dataclass
class Setup:
    name: str
    limit: MemorySizeLimit  # what the repository enforces in this setup
    line: str  # the start-up line that says so
    counter: Any = None  # a tokenizer that counts a memory the way the deciding model does (None: nothing counts)
    reads: Any = build_memory_text  # the text of a memory that this tokenizer counts


@contextmanager
def prepared(name, request, monkeypatch, tensorrt_embedder):
    """One of the five model setups, put in place of the settings (the models are the session's real ones, or a remote stand-in)."""
    match name:
        case "default":
            yield Setup(
                "default", MemorySizeLimit(embedder=510, reranker=445),
                "memory size limit: 445 tokens, counted with the reranker's tokenizer", tensorrt_embedder,
            )
        case "xlmr":
            xlmr = request.getfixturevalue("xlmr_reranker")
            for setting, value in (
                ("RERANKING_MODEL", XLM_ROBERTA_RERANKER), ("RERANKING_WORKERS", 1), ("RERANKING_TF32", False),
                ("RERANKING_MAX_BATCH", None), ("DENSE_SEARCH_CANDIDATES", 20),
            ):
                monkeypatch.setattr(settings, setting, value)  # the key of the shared engine: the runtime gets the one the fixture built
            yield Setup(
                "xlmr", MemorySizeLimit(embedder=510, reranker=444),
                "memory size limit: 444 tokens, counted with the reranker's tokenizer", TokenizerCounter(xlmr._tokenizer),
            )
        case "embedder-only":
            monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
            yield Setup(
                "embedder-only", MemorySizeLimit(embedder=510),
                "memory size limit: 510 tokens, counted with the embedder's tokenizer", tensorrt_embedder, build_embedding_text,
            )
        case "remote-counted":
            # A remote embedder whose tokenizer the operator names (here the file of the bge model that the local one counts with)
            request.getfixturevalue("isolated_qdrant")
            monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
            monkeypatch.setattr(settings, "EMBEDDING_TOKENIZER", str(tensorrt_model.fetch_model(
                settings.EMBEDDING_MODEL, settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL",
            ).tokenizer))
            with FakeEmbeddingProvider([0.25] * settings.EMBEDDING_DIMENSIONS) as provider:
                adapter_for("Ollama", provider, monkeypatch)
                monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "Ollama")
                yield Setup(
                    "remote-counted", MemorySizeLimit(embedder=510),
                    "memory size limit: 510 tokens, counted with the embedder's tokenizer", tensorrt_embedder, build_embedding_text,
                )
        case _:
            request.getfixturevalue("isolated_qdrant")  # collections of its own: the shared ones hold vectors of the TensorRT embedder
            monkeypatch.setattr(settings, "RERANKING_ENABLED", False)
            with FakeEmbeddingProvider([0.25] * settings.EMBEDDING_DIMENSIONS) as provider:
                adapter_for("Ollama", provider, monkeypatch)  # points OLLAMA_BASE_URL at the stand-in
                monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "Ollama")
                yield Setup(
                    "remote", MemorySizeLimit(uncounted=(EMBEDDER,)),
                    "memory size limit: no token limit, only the character limits apply "
                    "(the embedder is remote and has no tokenizer set: set EMBEDDING_TOKENIZER to count its tokens)",
                )


@pytest.fixture(params=["default", "xlmr", "embedder-only", "remote", "remote-counted"])
def setup(request, runtime_settings, monkeypatch, tensorrt_embedder):
    """Each of the five setups in turn."""
    with prepared(request.param, request, monkeypatch, tensorrt_embedder) as chosen:
        yield chosen


@pytest.fixture
def remote_setup(request, runtime_settings, monkeypatch, tensorrt_embedder):
    """A remote embedder and no reranker: no tokenizer is local."""
    with prepared("remote", request, monkeypatch, tensorrt_embedder) as chosen:
        yield chosen


@pytest.fixture(params=["default", "xlmr", "embedder-only", "remote-counted"])
def counted_setup(request, runtime_settings, monkeypatch, tensorrt_embedder):
    """Each setup in which a tokenizer is local, so that a memory can be refused for its tokens."""
    with prepared(request.param, request, monkeypatch, tensorrt_embedder) as chosen:
        yield chosen


@pytest.fixture
def quiet_logging(monkeypatch):
    """Run the lifespan without reconfiguring the test session's logging."""
    import app.config.logging_config

    monkeypatch.setattr(app.config.logging_config, "configure_logging", lambda **_: None)
    monkeypatch.setattr(main.atexit, "register", lambda *_: None)


@pytest.fixture
def server_left_as_found():
    """The shared FastMCP instance with its instructions and whatever a lifespan attached taken off again."""
    before, instructions = dict(vars(main.mcp)), main.mcp.instructions
    yield main.mcp
    for name in set(vars(main.mcp)) - set(before):
        delattr(main.mcp, name)
    for name, value in before.items():
        setattr(main.mcp, name, value)
    main.mcp.instructions = instructions


def startup_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if STARTUP_LINE.match(record.getMessage())]


def told_number(text: str) -> int | None:
    """The one number of tokens a text tells (None when it tells none)."""
    numbers = re.findall(r"(\d+) tokens", text)
    assert len(set(numbers)) <= 1, numbers
    return int(numbers[0]) if numbers else None


def a_memory_of(setup: Setup, tokens: int) -> MemoryCreate:
    return memory_with_tokens(setup.counter, tokens, setup.reads)


async def test_the_start_up_log_says_which_limit_the_runtime_enforces(setup, caplog):
    caplog.set_level(logging.INFO, logger="app.bootstrap")

    runtime = await build_runtime()
    await dispose_runtime(runtime)

    assert startup_lines(caplog) == [setup.line]  # one line, once the models have loaded
    assert runtime.size_limit == setup.limit
    assert runtime.size_limit.startup_line() == setup.line


async def test_the_instructions_and_the_descriptions_of_the_runtime_are_built_from_the_limit_it_enforces(setup):
    runtime = await build_runtime()
    try:
        create = runtime.registry.get_tool("create_memory").metadata
        update = runtime.registry.get_tool("update_memory").metadata
        told = [
            runtime.instructions, create.description, update.description,
            next(p.description for p in create.parameters if p.name == "content"),
        ]
    finally:
        await dispose_runtime(runtime)

    assert runtime.instructions == server_instructions(setup.limit)
    numbers = {told_number(text) for text in told}
    if setup.limit.decisive is None:
        assert numbers == {None}
        assert all("only the character limits of each field apply" in text for text in told)
    else:
        assert numbers == {setup.limit.decisive[1]}


async def test_a_memory_of_exactly_the_advertised_size_is_stored_and_one_token_more_is_refused(counted_setup):
    runtime = await build_runtime()
    try:
        told = told_number(runtime.instructions)
        tenant = Tenant(settings.DEFAULT_TENANT).id
        model, enforced = counted_setup.limit.decisive
        assert told == enforced
        stored, _ = await runtime.services.memory.create_memory(
            user_id=tenant, memory_data=a_memory_of(counted_setup, told),
        )
        with pytest.raises(MemoryTooLongError) as refused:
            await runtime.services.memory.create_memory(user_id=tenant, memory_data=a_memory_of(counted_setup, told + 1))
    finally:
        await dispose_runtime(runtime)

    assert stored.id is not None
    assert (refused.value.tokens, refused.value.limit, refused.value.model) == (told + 1, told, model)
    assert f"counted with the {model}'s tokenizer, the limit is {told}:" in str(refused.value)


async def test_with_no_local_tokenizer_nothing_is_told_and_nothing_is_refused_for_its_tokens(remote_setup):
    long_note = MemoryCreate(
        title="Remote", content=words(600), context="No tokenizer here", keywords=["k"], tags=["t"], importance=5,
    )
    runtime = await build_runtime()
    try:
        stored, _ = await runtime.services.memory.create_memory(
            user_id=Tenant(settings.DEFAULT_TENANT).id, memory_data=long_note,
        )
    finally:
        await dispose_runtime(runtime)

    assert told_number(runtime.instructions) is None
    assert stored.content == long_note.content  # a note of 600 tokens: only the character limits of the request model apply


async def test_a_client_is_told_the_limit_of_the_runtime_when_it_connects(setup, quiet_logging, server_left_as_found, caplog):
    caplog.set_level(logging.INFO, logger="app.bootstrap")

    async with Client(main.mcp) as client:
        instructions = client.instructions
        documented = (await client.call_tool("how_to_use_aximem_tool", {"tool_name": "create_memory"})).data["description"]

    assert instructions == server_instructions(setup.limit)
    assert told_number(documented) == told_number(instructions) == (setup.limit.decisive or (None, None))[1]
    assert startup_lines(caplog) == [setup.line]


async def test_a_client_that_was_told_the_limit_meets_it_over_mcp(counted_setup, quiet_logging, server_left_as_found):
    _, enforced = counted_setup.limit.decisive
    fits, over = a_memory_of(counted_setup, enforced), a_memory_of(counted_setup, enforced + 1)

    async with Client(main.mcp) as client:
        assert told_number(client.instructions) == enforced
        saved = await client.call_tool(
            "execute_aximem_tool", {"tool_name": "create_memory", "arguments": fits.model_dump(exclude_none=True)},
        )
        refused = await client.call_tool(
            "execute_aximem_tool",
            {"tool_name": "create_memory", "arguments": over.model_dump(exclude_none=True)},
            raise_on_error=False,
        )

    assert saved.data["id"]  # stored: the answer is the memory that was created
    assert saved.data["title"] == fits.title
    assert refused.is_error
    assert f"This memory is {enforced + 1} tokens counted with the" in refused.content[0].text
    assert f"tokenizer, the limit is {enforced}:" in refused.content[0].text


async def test_the_server_has_the_instructions_only_after_the_lifespan_has_built_them(
    runtime_settings, quiet_logging, server_left_as_found,
):
    main.mcp.instructions = None  # a server that has not started: nothing to tell yet

    async with main.lifespan(main.mcp):
        started = main.mcp.instructions

    assert started == server_instructions(MemorySizeLimit(embedder=510, reranker=445))
    assert "at most 445 tokens, counted with the reranker's tokenizer" in started
