# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The token window of the embedder and the reranker, and the size of a memory that fits it.

Both models read at most ``MODEL_WINDOW`` tokens and drop the rest without a word. The embedder
reads one text (``[CLS]`` text ``[SEP]``); the reranker reads a query and a memory together
(``[CLS]`` query ``[SEP]`` memory ``[SEP]`` for a BERT model, ``<s>`` query ``</s></s>`` memory
``</s>`` for an XLM-RoBERTa one). Each local model checks the text it really reads, counted with its
own tokenizer: the embedder the embedding text against its window, the reranker the labelled text
against its window less the room kept for a query. ``MemorySizeLimit`` holds the two numbers, and
is the one object that the size check, the server instructions, the tool descriptions and the
start-up log line all read, so the number a client is told is the number the server enforces.
This module only does arithmetic: it imports nothing of the application.
"""
from dataclasses import dataclass

# Tokens either model reads: 512, the position limit of both BERT-style models
MODEL_WINDOW = 512
# [CLS] and [SEP] around a single text, which is what the embedder reads (a BERT model; the embedder's own tokenizer says)
SINGLE_SPECIAL_TOKENS = 2
# [CLS], [SEP] and [SEP] around a query and a memory, which is what a BERT reranker reads (an
# XLM-RoBERTa one reads four: <s>, </s>, </s> and </s>)
PAIR_SPECIAL_TOKENS = 3
# The largest reserve that still leaves room for one token of memory beside the pair of a BERT reranker
MAX_QUERY_RESERVE = MODEL_WINDOW - PAIR_SPECIAL_TOKENS - 1

# The models that count a memory, named as a refusal and the log line name them
EMBEDDER = "embedder"
RERANKER = "reranker"


def embedder_token_limit(special_tokens: int = SINGLE_SPECIAL_TOKENS) -> int:
    """The most tokens the embedding text may have (without the special tokens) so that the embedder
    reads all of it: ``MODEL_WINDOW`` minus the ``special_tokens`` around a single text, 510 for a
    BERT model."""
    return MODEL_WINDOW - special_tokens


def memory_token_limit(reserved_query_tokens: int, special_tokens: int = PAIR_SPECIAL_TOKENS) -> int:
    """The most tokens a memory may have (without the special tokens) so that the reranker reads
    all of it.

    ``MODEL_WINDOW`` minus the tokens kept for the reranker's query minus the special tokens of a
    pair (three for a BERT model, ``special_tokens`` for any other): 512 - 64 - 3 = 445 with the
    default reserve and a BERT reranker, 512 - 64 - 4 = 444 with an XLM-RoBERTa one. The embedder,
    which reads one text and has no query beside it, has more room than that.
    """
    return MODEL_WINDOW - reserved_query_tokens - special_tokens


def tokenizer_of(model: str) -> str:
    """How a message names the tokenizer that counted: ``the reranker's tokenizer``."""
    return f"the {model}'s tokenizer"


@dataclass(frozen=True)
class MemorySizeLimit:
    """The most tokens a memory may have, for each local model that counts it.

    A model whose tokenizer the server does not hold (a remote provider, a reranker that is off)
    has no limit here: its field is None. With neither there is no token limit, and only the
    character limits of the request models apply.
    """

    embedder: int | None = None
    reranker: int | None = None

    @property
    def decisive(self) -> tuple[str, int] | None:
        """The model and the limit that clients are told, or None when there is no token limit.

        The reranker's, when the server holds its tokenizer: it leaves the least room (the query's
        reserve is taken off), so it is the one that decides in practice. Otherwise the embedder's.
        """
        if self.reranker is not None:
            return RERANKER, self.reranker
        if self.embedder is not None:
            return EMBEDDER, self.embedder
        return None

    def startup_line(self) -> str:
        """The one line the server logs once its models have loaded, which says what it enforces."""
        decisive = self.decisive
        if decisive is None:
            return "memory size limit: no token limit, only the character limits apply"
        model, tokens = decisive
        return f"memory size limit: {tokens} tokens, counted with {tokenizer_of(model)}"
