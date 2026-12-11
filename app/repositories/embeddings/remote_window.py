# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The tokenizer of a remote model, when the server holds one, and the window that model reads.

A remote embedder or reranker tokenizes on its own side, so the server can count what it reads only
with the same tokenizer. Two kinds exist: tiktoken, which knows the OpenAI models by name (the
embedding models of OpenAI and Azure OpenAI use ``cl100k_base`` and read 8191 tokens), and a
Hugging Face ``tokenizer.json`` that the operator names for any other model (Ollama, a gateway, a
rerank service). With a tokenizer the server counts a memory against the model's window as it does
for a local model; without one it keeps no token limit for that model and says so at start-up.

``EMBEDDING_TOKENIZER`` and ``RERANKING_TOKENIZER`` name the tokenizer (a tiktoken encoding such as
``cl100k_base``, or the path of a ``tokenizer.json``); ``EMBEDDING_WINDOW`` and ``RERANKING_WINDOW``
say how many tokens the model reads (8191 for a tiktoken encoding and 512 for a tokenizer file, when
the setting is blank). Nothing is downloaded from here except the data tiktoken fetches for an
encoding on first use, bounded like the one of the token counter
(``TIKTOKEN_LOAD_TIMEOUT_SECONDS``).
"""
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer

from app.config.settings import settings
from app.protocols.embedding_protocol import TextWindow
from app.repositories.embeddings.model_profile import ModelProfile
from app.utils.token_counter import load_named_encoding
from app.utils.token_window import MODEL_WINDOW

logger = logging.getLogger(__name__)

# What the embedding models of OpenAI (text-embedding-3-small, text-embedding-3-large and
# text-embedding-ada-002) accept: 8191 tokens, tiktoken's cl100k_base counts them
TIKTOKEN_WINDOW = 8191


@dataclass(frozen=True)
class HeldTokenizer:
    """A tokenizer the server holds for a remote model.

    ``count`` gives the tokens of each text in full, ``single_special`` and ``pair_special`` the
    tokens the model adds around one text and around a query and a document (tiktoken adds none),
    ``window`` the most tokens the model reads unless the operator says another number, and
    ``source`` what the log line says it is.
    """

    count: Callable[[list[str]], list[int]]
    single_special: int
    pair_special: int
    window: int
    source: str


def _tiktoken_tokenizer(name: str) -> HeldTokenizer:
    """The tokenizer of a tiktoken encoding, loaded within ``TIKTOKEN_LOAD_TIMEOUT_SECONDS``."""
    encoding = load_named_encoding(name, settings.TIKTOKEN_LOAD_TIMEOUT_SECONDS)

    def count(texts: list[str]) -> list[int]:
        return [len(encoding.encode(text, disallowed_special=())) for text in texts]

    return HeldTokenizer(count, 0, 0, TIKTOKEN_WINDOW, f"tiktoken {name}")


def _file_tokenizer(setting: str, path: Path) -> HeldTokenizer:
    """The tokenizer in the ``tokenizer.json`` at ``path``, which counts a text in full.

    Raises:
        ValueError: ``setting`` names a file that is not there or that cannot be parsed
    """
    if not path.is_file():
        raise ValueError(
            f"{setting} names {str(path)!r}, which is not a tokenizer.json file that exists",
        )
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as exc:  # the tokenizers library raises a bare Exception for a bad file
        raise ValueError(
            f"{setting} names {str(path)!r}, which cannot be parsed as a tokenizer "
            f"({type(exc).__name__}: {exc})",
        ) from exc
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count(texts: list[str]) -> list[int]:
        return [len(found.ids) for found in tokenizer.encode_batch(texts, add_special_tokens=False)]

    return HeldTokenizer(
        count,
        int(tokenizer.num_special_tokens_to_add(is_pair=False)),
        int(tokenizer.num_special_tokens_to_add(is_pair=True)),
        MODEL_WINDOW,
        f"tokenizer file {path.name}",
    )


def hold_tokenizer(setting: str, named: str, models: tuple[str, ...] = ()) -> HeldTokenizer | None:
    """The tokenizer for a remote model, or None when the server holds none.

    ``named`` is the value of the setting (``EMBEDDING_TOKENIZER`` or ``RERANKING_TOKENIZER``): a
    tiktoken encoding name or the path of a ``tokenizer.json``. A blank value asks tiktoken for the
    encoding of each of ``models`` in turn (the model names of OpenAI and Azure OpenAI), and is None
    for a model it does not know, which is any model that is not an OpenAI one.

    Raises:
        ValueError: ``named`` is neither a tiktoken encoding nor a tokenizer file that can be read
        TokenizerUnavailableError: tiktoken's data for the encoding could not be loaded
    """
    name = named.strip()
    if not name:
        for model in models:
            try:
                return _tiktoken_tokenizer(tiktoken.encoding_name_for_model(model))
            except KeyError:
                continue  # not a model tiktoken knows
        return None
    if name in tiktoken.list_encoding_names():
        return _tiktoken_tokenizer(name)
    return _file_tokenizer(setting, Path(name).expanduser())


class RemoteTextWindow:
    """What the server knows of the text a remote embedder reads: its tokenizer, its window and the
    prefixes the adapter writes before a text (they are the settings of ``EMBEDDING_*_PREFIX``,
    read when asked, as the adapter reads them when it embeds)."""

    def __init__(self, held: HeldTokenizer, window: int, model: str) -> None:
        self._held = held
        self._window = window
        self._model = model

    def count_tokens(self, texts: list[str]) -> list[int]:
        """The tokens of each text in full, without special tokens."""
        return self._held.count(texts)

    @property
    def text_special_tokens(self) -> int:
        """The tokens the model adds around a single text."""
        return self._held.single_special

    @property
    def profile(self) -> ModelProfile:
        """The window of the model and the prefixes of its texts."""
        return ModelProfile(
            repository=self._model,
            window=self._window,
            query_prefix=settings.EMBEDDING_QUERY_PREFIX,
            document_prefix=settings.EMBEDDING_DOCUMENT_PREFIX,
        )


class RemotePairWindow:
    """What the server knows of the pair a remote reranker reads: its tokenizer, its window and the
    special tokens of a pair."""

    def __init__(self, held: HeldTokenizer, window: int) -> None:
        self._held = held
        self.window = window
        self.pair_special_tokens = held.pair_special

    def count_tokens(self, texts: list[str]) -> list[int]:
        """The tokens of each text in full, without special tokens."""
        return self._held.count(texts)


def remote_text_window(models: tuple[str, ...], model: str) -> RemoteTextWindow | None:
    """The window of the remote embedder named by the settings, or None when no tokenizer is held.

    ``models`` are the names tiktoken is asked about when ``EMBEDDING_TOKENIZER`` is blank (the
    OpenAI and Azure OpenAI adapters pass theirs; any other adapter passes none), ``model`` is how
    the profile names the model.
    """
    held = hold_tokenizer("EMBEDDING_TOKENIZER", settings.EMBEDDING_TOKENIZER, models)
    if held is None:
        return None
    window = settings.EMBEDDING_WINDOW or held.window
    logger.info(f"remote embedder counted with {held.source}, reads {window} tokens")
    return RemoteTextWindow(held, window, model)


def remote_pair_window() -> RemotePairWindow | None:
    """The window of the remote reranker named by the settings, or None without a tokenizer."""
    held = hold_tokenizer("RERANKING_TOKENIZER", settings.RERANKING_TOKENIZER)
    if held is None:
        return None
    window = settings.RERANKING_WINDOW or MODEL_WINDOW
    logger.info(f"remote reranker counted with {held.source}, reads {window} tokens")
    return RemotePairWindow(held, window)


class WithTextWindow:
    """An embeddings adapter of a remote provider, which may hold the tokenizer of its model.

    ``text_window`` is None until the adapter loads one (``remote_text_window``): the server then
    has no token limit to enforce for that embedder.
    """

    text_window: RemoteTextWindow | None = None


def text_window_of(adapter: object) -> TextWindow | None:
    """The window of an embeddings adapter: the adapter itself when it holds its tokenizer (the
    local embedder), the one a remote adapter loaded, or None."""
    if isinstance(adapter, TextWindow):
        return adapter
    return adapter.text_window if isinstance(adapter, WithTextWindow) else None
