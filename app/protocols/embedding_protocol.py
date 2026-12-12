# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Provider-independent contract for generating embeddings."""

from typing import Protocol, runtime_checkable

# Most texts one request to a batching provider may carry. ``generate_embeddings`` accepts any
# number of texts; an adapter that sends them in groups never sends more than this per request.
EMBEDDING_BATCH_LIMIT = 256


class EmbeddingsAdapter(Protocol):
    """Contract for an Embeddings Adapter

    A model may read a search query and a stored text differently (a prefix written before each,
    an instruction before the query). ``generate_embedding`` and ``generate_embeddings`` embed a
    **stored text** (the document side); a search embeds its query with ``embed_query``. An
    adapter whose model treats both alike answers both with the same vector.

    What a model needs written before a text, and how it pools, is the adapter's business: a caller
    passes the text as it is and never sees a prefix.
    """
    async def generate_embedding(self, text: str) -> list[float]:
        ...

    async def embed_query(self, text: str) -> list[float]:
        """The vector of a search query (the query side of the model)."""
        ...

    async def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Embed several texts; the result has one vector per text, in the order given.

        An empty list yields an empty list without contacting the provider.
        """
        ...


@runtime_checkable
class TokenCounting(Protocol):
    """What an embeddings adapter adds when the server holds the tokenizer of its model.

    The local TensorRT embedder has it. A remote provider tokenizes on its own side, so the server
    cannot count a text's tokens for it unless it holds the same tokenizer; without one it has no
    token limit to enforce for it (only the character limits of the request models).
    """

    def count_tokens(self, texts: list[str]) -> list[int]:
        """The tokens of each text, in full and without the special tokens ``[CLS]`` and
        ``[SEP]``."""
        ...


class WindowProfile(Protocol):
    """What a model's profile says about the text it reads: the most tokens it reads and what is
    written before a search query and before a stored text.

    The profile of the local embedder (``ModelProfile``) has it; so does the one the server makes
    for a remote model whose tokenizer it holds.
    """

    @property
    def window(self) -> int:
        """The most tokens the model reads of one text, special tokens and prefix included."""
        ...

    @property
    def query_prefix(self) -> str:
        """The text written before a search query (blank: none)."""
        ...

    @property
    def document_prefix(self) -> str:
        """The text written before a stored text (blank: none)."""
        ...


@runtime_checkable
class TextWindow(TokenCounting, Protocol):
    """What an embeddings adapter adds when the server holds the tokenizer of its model: the special
    tokens the model puts around the one text it reads and the window and the prefixes that its
    profile gives, which together say how much of a text the model reads.

    The local TensorRT embedder has it, and so has a remote one whose tokenizer the operator named
    (``EMBEDDING_TOKENIZER``) or that tiktoken knows by name (the OpenAI models). A remote provider
    with no tokenizer here has nothing to say.
    """

    @property
    def text_special_tokens(self) -> int:
        """The tokens the model adds around a single text: 2 for a BERT model ([CLS] and [SEP])."""
        ...

    @property
    def profile(self) -> WindowProfile:
        """The window of the model and the prefixes written before its texts."""
        ...
