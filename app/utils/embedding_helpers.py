# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Text preparation shared by embedding workflows and repositories"""

import logging

from app.models.memory_models import MemoryCreate

logger = logging.getLogger(__name__)


def build_embedding_text(memory_data: MemoryCreate) -> str:
    """Build combined text for embedding generation

    Combines title, content, context, keywords and tags into a single
    text string optimized for semantic search.

    Args:
        memory_data: Memory creation

    Returns:
        Combined text string for embedding
    """
    parts = []

    if memory_data.title:
        parts.append(memory_data.title)

    if memory_data.content:
        parts.append(memory_data.content)

    if memory_data.context:
        parts.append(memory_data.context)

    if memory_data.keywords:
        parts.append(" ".join(memory_data.keywords))

    if memory_data.tags:
        parts.append(" ".join(memory_data.tags))

    combined = " ".join(parts)
    logger.debug(f"Built embedding text: {len(combined)} characters")

    return combined


def build_memory_text(memory: MemoryCreate) -> str:
    """The text the reranker reads for a memory: the same fields as the embedding text, with a
    label before each.

    It is longer than ``build_embedding_text`` by the labels (about 20 tokens), so the size check
    counts both. A ``Memory`` is a ``MemoryCreate`` with its stored fields, so either can be given.
    """
    memory_parts = []

    memory_parts.append(f"Title: {memory.title or ''}")
    memory_parts.append(f"Content: {memory.content or ''}")

    if memory.context:
        memory_parts.append(f"Context: {memory.context}")

    if memory.keywords:
        keywords = ", ".join(memory.keywords)
        memory_parts.append(f"Keywords: {keywords}")

    if memory.tags:
        tags = ", ".join(memory.tags)
        memory_parts.append(f"Tags: {tags}")

    return "\n".join(memory_parts)


# What the reranker's query side starts with when the search has a reason; the query follows it
QUERY_PREFIX = "query: "


def build_contextual_query(query: str, context: str) -> str:
    return f"{QUERY_PREFIX}{query}, context: {context}"
