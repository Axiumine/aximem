# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Wrappers around the production embedder for the tests that must inject what a model cannot do on demand.

Vectors always come from the real TensorRT embedder on the GPU (the ``tensorrt_embedder`` session
fixture). These wrappers only add the things the model cannot produce by itself: a record of the
calls, a delay or a gate inside a call, code that runs in the middle of a call, a failure on cue, or a
vector of another width than the model's. Nothing here computes a vector.
"""
import dataclasses
import math
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from app.config.settings import settings


def cosine(left: list[float], right: list[float]) -> float:
    """Cosine similarity of two vectors."""
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right)))


async def similarity(embedder: Any, left: Any, right: Any) -> float:
    """Cosine similarity of two texts, or of two ``MemoryCreate`` objects (their embedding text), under ``embedder``."""
    from app.models.memory_models import MemoryCreate
    from app.utils.embedding_helpers import build_embedding_text

    def text_of(item: Any) -> str:
        return build_embedding_text(item) if isinstance(item, MemoryCreate) else item

    first, second = await embedder.generate_embeddings([text_of(left), text_of(right)])
    return cosine(first, second)


def spy_on(real: Any) -> MagicMock:
    """The real embedder behind ``AsyncMock`` spies: every entry point records its calls and passes through.

    ``generate_embedding`` and ``generate_embeddings`` are the document side (a save, an edit, a re-embedding),
    ``embed_query`` is the query side (a search). A test injects a fault by assigning ``side_effect`` to one of
    the spies, which then replaces the pass-through for that entry point. ``count_tokens``,
    ``text_special_tokens`` and ``profile`` (how the repository checks the size of a memory) pass through too, when the real
    embedder has them.
    """
    spy = MagicMock()
    spy.real = real
    spy.generate_embedding = AsyncMock(wraps=real.generate_embedding)
    spy.embed_query = AsyncMock(wraps=real.embed_query)
    spy.generate_embeddings = AsyncMock(wraps=real.generate_embeddings)
    if hasattr(real, "count_tokens"):
        spy.count_tokens = MagicMock(wraps=real.count_tokens)
        spy.text_special_tokens = real.text_special_tokens  # the special tokens its window has to hold around a text
        spy.profile = real.profile  # its window and its prefixes
    else:
        del spy.count_tokens  # a MagicMock would otherwise count as an embedder that can count tokens
        del spy.text_special_tokens
        del spy.profile
    return spy


def failing_on(real_method: Callable[..., Awaitable[Any]], *, call: int, error: Exception):
    """A ``side_effect`` that passes every call to ``real_method`` except the numbered one (from 1), which raises."""
    seen = 0

    async def run(*args: Any, **kwargs: Any) -> Any:
        nonlocal seen
        seen += 1
        if seen == call:
            raise error
        return await real_method(*args, **kwargs)

    return run


class DelegatingEmbedder:
    """The real embedder; a subclass overrides ``generate_embedding`` to add timing, hooks or faults.

    ``generate_embeddings`` and ``embed_query`` go through ``generate_embedding``, so an override applies to
    batches and to a search's query too. The real embedder's own query side (a prefix a model needs) is not
    reached through this wrapper: a test of that side uses the embedder itself.
    """

    def __init__(self, real: Any):
        self.real = real

    async def generate_embedding(self, text: str) -> list[float]:
        return await self.real.generate_embedding(text)

    async def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [await self.generate_embedding(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return await self.generate_embedding(text)


class ProfiledEmbedder(DelegatingEmbedder):
    """The real embedder as a model with another window or other prefixes would be: its tokenizer counts, its engine embeds, and
    the profile it reports is the real one with ``profile`` fields replaced.

    The size check of a memory reads the window, the special tokens and the prefixes of the embedder, so a test of what a model
    with a window of 256 or 2048 tokens leaves for a memory needs no engine of its own: the tokenizer that counts is the real one.
    """

    def __init__(self, real: Any, **profile: Any):
        super().__init__(real)
        self.profile = dataclasses.replace(real.profile, **profile)

    @property
    def text_special_tokens(self) -> int:
        return int(self.real.text_special_tokens)

    def count_tokens(self, texts: list[str]) -> list[int]:
        return list(self.real.count_tokens(texts))


class WindowedReranker:
    """The real reranker as a model with another window would be: its tokenizer counts and its engine scores, and it says it
    reads ``window`` tokens of a pair."""

    def __init__(self, real: Any, window: int):
        self.real = real
        self.window = window
        self.pair_special_tokens = real.pair_special_tokens

    def count_tokens(self, texts: list[str]) -> list[int]:
        return list(self.real.count_tokens(texts))

    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        return await self.real.rerank(query=query, documents=documents)


class NarrowedEmbedder(DelegatingEmbedder):
    """The real vector cut to ``settings.EMBEDDING_DIMENSIONS`` components and scaled back to length 1.

    The model has one width (384), so a test of a change of embedding width needs this wrapper: the
    components are the model's own, only their number follows the configuration at call time.
    """

    async def generate_embedding(self, text: str) -> list[float]:
        vector = (await self.real.generate_embedding(text))[: settings.EMBEDDING_DIMENSIONS]
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector]


class MigratingEmbedder(DelegatingEmbedder):
    """The real embedder as a migration to another model leaves it: every vector differs from the stored one.

    Each text is embedded with a prefix, so a stored vector that a failed migration did not put back
    shows as a cosine below 1 against the original text. ``stop`` is awaited on call number ``stop_at``
    (counted from 1) and may raise, or hold the call while a signal is delivered.
    """

    PREFIX = "migrated: "

    def __init__(
        self, real: Any, *, stop_at: int | None = None, stop: Callable[[], Awaitable[None]] | None = None,
    ):
        super().__init__(real)
        self.calls = 0
        self.stop_at = stop_at
        self.stop = stop

    async def generate_embedding(self, text: str) -> list[float]:
        self.calls += 1
        if self.stop is not None and self.calls == self.stop_at:
            await self.stop()
        return await super().generate_embedding(self.PREFIX + text)
