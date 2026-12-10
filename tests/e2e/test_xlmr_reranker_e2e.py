# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The whole stack with a reranker of another tokenizer family (``BAAI/bge-reranker-base``, XLM-RoBERTa).

A memory that the embedder reads whole but that the reranker's own tokenizer counts too long is refused over REST and MCP
with the reranker's count and limit (444: its pair has four special tokens), a memory at that limit is stored and found, and
a long query reports what the reranker read, in tokens of the embedder.
"""
from string import ascii_lowercase

import pytest

from tests.token_limit_support import TokenizerCounter, memory_with_tokens

LIMIT = 444  # 512 - 64 reserved for the query - 4 special tokens of the pair


@pytest.fixture(scope="module")
def reranker_adapter(xlmr_reranker):
    """The XLM-RoBERTa reranker, in place of the default one that every other end-to-end module runs on."""
    return xlmr_reranker


def payload(memory):
    return {
        "title": memory.title, "content": memory.content, "context": memory.context,
        "keywords": memory.keywords, "tags": memory.tags, "importance": 7,
    }


def a_query(tokens: int) -> str:
    return " ".join(ascii_lowercase[index % 26] for index in range(tokens))


async def test_a_memory_over_the_limit_of_the_reranker_is_refused_over_rest_with_its_count(http_client, xlmr_reranker):
    counter = TokenizerCounter(xlmr_reranker._tokenizer)

    stored = await http_client.post("/api/v1/memories", json=payload(memory_with_tokens(counter, LIMIT)))
    refused = await http_client.post("/api/v1/memories", json=payload(memory_with_tokens(counter, LIMIT + 1)))

    assert stored.status_code == 201, stored.text
    assert refused.status_code == 400
    assert f"This memory is {LIMIT + 1} tokens counted with the reranker's tokenizer, the limit is {LIMIT}:" in refused.text


async def test_the_same_refusal_reaches_an_mcp_client(mcp_client, xlmr_reranker):
    over = memory_with_tokens(TokenizerCounter(xlmr_reranker._tokenizer), LIMIT + 1)

    result = await mcp_client.call_tool(
        "execute_aximem_tool", {"tool_name": "create_memory", "arguments": payload(over)}, raise_on_error=False,
    )

    assert result.is_error
    assert f"This memory is {LIMIT + 1} tokens counted with the reranker's tokenizer, the limit is {LIMIT}:" in result.content[0].text


async def test_a_memory_at_the_limit_is_found_and_a_long_query_reports_what_the_reranker_read(http_client, xlmr_reranker):
    counter = TokenizerCounter(xlmr_reranker._tokenizer)
    largest = memory_with_tokens(counter, LIMIT, title="Largest")
    small = {"content": "A short note about the cache", "context": "Small", "keywords": ["cache"], "tags": ["note"]}
    for body in (payload(largest), {"title": "Small one", **small, "importance": 7}, {"title": "Small two", **small, "importance": 7}):
        assert (await http_client.post("/api/v1/memories", json=body)).status_code == 201

    response = await http_client.post(
        "/api/v1/memories/search", json={"query": a_query(700), "query_context": "why", "k": 2, "include_links": 0},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["primary_memories"]
    assert (body["query_cut"]["query_tokens"], body["query_cut"]["embedder_read"], body["query_cut"]["reranker_read"]) == (
        700, 510, 61,  # the 64 tokens of room, less "query:", which this tokenizer makes three tokens
    )


async def test_a_client_is_told_the_limit_of_this_reranker_and_not_the_default_one(mcp_client):
    told = mcp_client.initialize_result.instructions
    documented = (await mcp_client.call_tool("how_to_use_aximem_tool", {"tool_name": "create_memory"})).data["description"]

    assert f"at most {LIMIT} tokens, counted with the reranker's tokenizer" in told
    assert f"a memory over {LIMIT} tokens, counted with the reranker's tokenizer, is refused" in documented
    assert "445" not in told + documented
