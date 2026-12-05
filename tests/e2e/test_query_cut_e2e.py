# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A query longer than the models read is answered with ``query_cut`` over REST and MCP, and a short one carries none."""
from string import ascii_lowercase

import pytest

from tests.token_limit_support import memory_with_tokens

WARNING = (
    "Your query is 700 tokens: vector search read the first 510, the reranker at least the first 62 and keyword search "
    "all 700 words. "
    "Use a short query (under ~50 words) and put the reason in query_context."
)


def a_query(tokens: int) -> str:
    return " ".join(ascii_lowercase[index % 26] for index in range(tokens))


@pytest.fixture
async def memories(http_client, tensorrt_embedder):
    """A memory at the size limit and two small ones, so that a search with k=2 reranks all three."""
    largest = memory_with_tokens(tensorrt_embedder, 445, title="Largest")
    small = {"content": "A short note about the cache", "context": "Small", "keywords": ["cache"], "tags": ["note"]}
    for payload in (
        {"title": largest.title, "content": largest.content, "context": largest.context,
         "keywords": largest.keywords, "tags": largest.tags},
        {"title": "Small one", **small},
        {"title": "Small two", **small},
    ):
        response = await http_client.post("/api/v1/memories", json={**payload, "importance": 7})
        assert response.status_code == 201, response.text


async def test_rest_search_reports_what_each_step_read_of_a_long_query(http_client, memories):
    response = await http_client.post(
        "/api/v1/memories/search", json={"query": a_query(700), "query_context": "why", "k": 2, "include_links": 0},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query_cut"] == {
        "query_tokens": 700, "embedder_read": 510, "reranker_read": 62, "keyword_read": 700, "warning": WARNING,
    }
    assert body["truncated"] is False
    assert body["primary_memories"]


async def test_rest_search_of_a_short_query_carries_no_query_cut(http_client, memories):
    response = await http_client.post(
        "/api/v1/memories/search",
        json={"query": "a short note about the cache", "query_context": "testing", "k": 2, "include_links": 0},
    )

    assert response.status_code == 200
    assert response.json()["query_cut"] is None


async def test_mcp_query_memory_reports_the_cut_the_same_way(mcp_client, memories):
    result = await mcp_client.call_tool("execute_aximem_tool", {
        "tool_name": "query_memory",
        "arguments": {"query": a_query(700), "query_context": "why", "k": 2, "include_links": 0},
    })

    assert result.data["query_cut"]["warning"] == WARNING
    assert result.data["query_cut"]["reranker_read"] == 62
