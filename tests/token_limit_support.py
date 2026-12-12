# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Memories of an exact size in tokens, for the tests of the token limit.

The words below are one token each in the vocabulary of both models, so the size of a memory is a count of words plus the
fixed part (the title, the context, the keyword, the tag and, in the reranker's text, the labels). The size is always
measured with the real tokenizer, never assumed. A memory has two sizes: the embedding text that the embedder reads and the
labelled text that the reranker reads; ``memory_with_tokens`` sets the size of either.
"""
from collections.abc import Callable
from itertools import cycle, islice
from typing import Any

from app.models.memory_models import MemoryCreate
from app.repositories.embeddings.tensorrt_model import counting_tokenizer
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import MemorySizeLimit

ONE_TOKEN_WORDS = ["db", "ok", "go", "id", "no", "up", "is", "it"]

# What the default models enforce: a BERT reranker (445) and a BERT embedder (510), both counting in the same vocabulary
DEFAULT_SIZE_LIMIT = MemorySizeLimit(embedder=510, reranker=445)


class TokenizerCounter:
    """``count_tokens`` over a tokenizer, for the tests that hold a tokenizer and no embedder.

    Both default models share one vocabulary, so the tokenizer of the reranker counts as the embedder's does.
    """

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = counting_tokenizer(tokenizer)

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(encoding.ids) for encoding in self._tokenizer.encode_batch(texts, add_special_tokens=False)]


def tokens_of(counter: Any, memory: MemoryCreate, reads: Callable[[MemoryCreate], str] = build_memory_text) -> int:
    """The tokens of the text of a memory that a model reads, counted by that model's ``counter``.

    ``reads`` is the labelled text the reranker reads (the default) or ``build_embedding_text``, which the embedder reads.
    """
    return counter.count_tokens([reads(memory)])[0]


def words(count: int) -> str:
    return " ".join(islice(cycle(ONE_TOKEN_WORDS), count))


def memory_with_tokens(
    counter: Any, target: int, reads: Callable[[MemoryCreate], str] = build_memory_text, *, unvalidated: bool = False,
    **fields: Any,
) -> MemoryCreate:
    """A valid memory whose text that ``reads`` gives has exactly ``target`` tokens under ``counter``; ``fields`` replace the fixed part.

    ``unvalidated`` builds the memory without the character limits of the request model (``MemoryCreate`` stops a content at
    2,000 characters, which is a few hundred tokens): for a model whose window is thousands of tokens long, where the limit
    to test lies far beyond what a request can carry.
    """
    values: dict[str, Any] = {
        "title": "Limit", "context": "Boundary", "keywords": ["k"], "tags": ["t"], "importance": 5, **fields,
    }
    build = MemoryCreate.model_construct if unvalidated else MemoryCreate
    count = target
    for _ in range(3):  # each word is one token, so one correction lands on the target
        memory = build(content=words(count), **values)
        count += target - tokens_of(counter, memory, reads)
    memory = build(content=words(count), **values)
    assert tokens_of(counter, memory, reads) == target
    return memory


def embedding_text_with_tokens(counter: Any, target: int, **fields: Any) -> MemoryCreate:
    """A valid memory whose embedding text has exactly ``target`` tokens under ``counter`` (its labelled text has more)."""
    return memory_with_tokens(counter, target, build_embedding_text, **fields)
