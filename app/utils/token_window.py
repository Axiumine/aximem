# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The token window of the embedder and the reranker, and the size of a memory that fits it.

Each model reads at most as many tokens as its own window and drops the rest without a word. The
embedder reads one text (``[CLS]`` text ``[SEP]`` for a BERT model, with the document prefix of
models such as e5 and nomic written before the text); the reranker reads a query and a memory
together (``[CLS]`` query ``[SEP]`` memory ``[SEP]`` for a BERT model, ``<s>`` query ``</s></s>``
memory ``</s>`` for an XLM-RoBERTa one). Each model that the server can count for checks the text it
really reads, counted with its own tokenizer: the embedder the embedding text against its window
less the special tokens and the prefix, the reranker the labelled text against its window less the
room kept for a query. ``MemorySizeLimit`` holds the two numbers, and is the one object that the
size check, the server instructions, the tool descriptions and the start-up log line all read, so
the number a client is told is the number the server enforces.
This module only does arithmetic: it imports nothing of the application.
"""
from dataclasses import dataclass

# The window of the models the server ships with (512, the position limit of the BERT-style
# models) and the window that a model with no other is taken to read; a model states its own
# through its profile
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
# The setting that names the tokenizer the server counts a remote model with
TOKENIZER_SETTINGS = {EMBEDDER: "EMBEDDING_TOKENIZER", RERANKER: "RERANKING_TOKENIZER"}


def embedder_token_limit(
    window: int, special_tokens: int = SINGLE_SPECIAL_TOKENS, prefix_tokens: int = 0,
) -> int:
    """The most tokens a text may have (without the special tokens and the prefix) so that the
    embedder reads all of it: its ``window`` minus the ``special_tokens`` around a single text and
    minus the ``prefix_tokens`` of the prefix written before the text. 510 for a BERT model of 512
    tokens that has no prefix, 508 for the same model with the prefix ``passage: `` of e5."""
    return window - special_tokens - prefix_tokens


def memory_token_limit(
    window: int, reserved_query_tokens: int, special_tokens: int = PAIR_SPECIAL_TOKENS,
) -> int:
    """The most tokens a memory may have (without the special tokens) so that the reranker reads
    all of it.

    The ``window`` of the reranker minus the tokens kept for its query minus the special tokens of
    a pair (three for a BERT model, ``special_tokens`` for any other): 512 - 64 - 3 = 445 with the
    default reserve and a BERT reranker of 512 tokens, 512 - 64 - 4 = 444 with an XLM-RoBERTa one.
    The reranker has no prefix: only an embedder writes one before its text.
    """
    return window - reserved_query_tokens - special_tokens


def tokenizer_of(model: str) -> str:
    """How a message names the tokenizer that counted: ``the reranker's tokenizer``."""
    return f"the {model}'s tokenizer"


@dataclass(frozen=True)
class MemorySizeLimit:
    """The most tokens a memory may have, for each model that the server can count for.

    A model whose tokenizer the server does not hold (a remote provider with no tokenizer named for
    it) has no limit here: its field is None, and it is named in ``uncounted`` when it exists at
    all (a reranker that is off is not). With neither there is no token limit, and only the
    character limits of the request models apply.
    """

    embedder: int | None = None
    reranker: int | None = None
    uncounted: tuple[str, ...] = ()

    @property
    def decisive(self) -> tuple[str, int] | None:
        """The model and the limit that clients are told, or None when there is no token limit.

        The smaller of the limits the server holds, the one that leaves the least room: the
        reranker's with the models the server ships with (the query's reserve is taken off), the
        embedder's when its window is the shorter one. The reranker's on a tie.
        """
        limits = ((RERANKER, self.reranker), (EMBEDDER, self.embedder))
        held = [(model, limit) for model, limit in limits if limit is not None]
        return min(held, key=lambda pair: pair[1], default=None)

    def startup_line(self) -> str:
        """The one line the server logs once its models have loaded, which says what it enforces and
        which remote model it cannot count for."""
        decisive = self.decisive
        if decisive is None:
            line = "memory size limit: no token limit, only the character limits apply"
        else:
            model, tokens = decisive
            line = f"memory size limit: {tokens} tokens, counted with {tokenizer_of(model)}"
        return line + "".join(_uncounted_note(model) for model in self.uncounted)


def _uncounted_note(model: str) -> str:
    """What the start-up line adds for a remote model that the server holds no tokenizer for."""
    setting = TOKENIZER_SETTINGS[model]
    return f" (the {model} is remote and has no tokenizer set: set {setting} to count its tokens)"
