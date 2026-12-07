# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Memories of an exact size in tokens, for the tests of the token limit.

The words below are one token each in the vocabulary of both models, so the size of a memory is a count of words plus the
fixed part (the title, the context, the keyword, the tag and the labels of the reranker's view). The size is always measured
with the real tokenizer, never assumed.
"""
from itertools import cycle, islice
from typing import Any

from app.models.memory_models import MemoryCreate
from app.repositories.embeddings.tensorrt_model import counting_tokenizer
from app.utils.embedding_helpers import build_embedding_text, build_memory_text

ONE_TOKEN_WORDS = ["db", "ok", "go", "id", "no", "up", "is", "it"]


class TokenizerCounter:
    """``count_tokens`` over a tokenizer, for the tests that hold a tokenizer and no embedder.

    Both models share one vocabulary, so the tokenizer of the reranker counts as the embedder's does.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = counting_tokenizer(tokenizer)

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(encoding.ids) for encoding in self._tokenizer.encode_batch(texts, add_special_tokens=False)]


def tokens_of(counter: Any, memory: MemoryCreate) -> int:
    """The tokens of the longer of the two views of a memory, counted by ``counter`` (an embedder's ``count_tokens``)."""
    return max(counter.count_tokens([build_embedding_text(memory), build_memory_text(memory)]))


def words(count: int) -> str:
    return " ".join(islice(cycle(ONE_TOKEN_WORDS), count))


def memory_with_tokens(counter: Any, target: int, **fields: Any) -> MemoryCreate:
    """A valid memory whose longer view has exactly ``target`` tokens; ``fields`` replace the fixed part."""
    values: dict[str, Any] = {
        "title": "Limit", "context": "Boundary", "keywords": ["k"], "tags": ["t"], "importance": 5, **fields,
    }
    count = target
    for _ in range(3):  # each word is one token, so one correction lands on the target
        memory = MemoryCreate(content=words(count), **values)
        count += target - tokens_of(counter, memory)
    memory = MemoryCreate(content=words(count), **values)
    assert tokens_of(counter, memory) == target
    return memory
