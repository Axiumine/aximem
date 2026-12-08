# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The token window of the embedder and the reranker, and the size of a memory that fits it.

Both models read at most ``MODEL_WINDOW`` tokens and drop the rest without a word. The embedder
reads one text (``[CLS]`` text ``[SEP]``); the reranker reads a query and a memory together
(``[CLS]`` query ``[SEP]`` memory ``[SEP]`` for a BERT model, ``<s>`` query ``</s></s>`` memory
``</s>`` for an XLM-RoBERTa one). A memory is accepted only when the reranker can read all of it
beside a query of the reserved size, so the one number below is what both models and the size check
share; a reranker whose pair has another number of special tokens passes its own to
``memory_token_limit``. This module only does arithmetic: it imports nothing.
"""

# Tokens either model reads: 512, the position limit of both BERT-style models
MODEL_WINDOW = 512
# [CLS] and [SEP] around a single text, which is what the embedder reads
SINGLE_SPECIAL_TOKENS = 2
# [CLS], [SEP] and [SEP] around a query and a memory, which is what a BERT reranker reads (an
# XLM-RoBERTa one reads four: <s>, </s>, </s> and </s>)
PAIR_SPECIAL_TOKENS = 3
# The largest reserve that still leaves room for one token of memory beside the pair of a BERT reranker
MAX_QUERY_RESERVE = MODEL_WINDOW - PAIR_SPECIAL_TOKENS - 1


def memory_token_limit(reserved_query_tokens: int, special_tokens: int = PAIR_SPECIAL_TOKENS) -> int:
    """The most tokens a memory may have (without the special tokens) so that the reranker reads
    all of it.

    ``MODEL_WINDOW`` minus the tokens kept for the reranker's query minus the special tokens of a
    pair (three for a BERT model, ``special_tokens`` for any other): 512 - 64 - 3 = 445 with the
    default reserve and a BERT reranker. The embedder, which reads one text and so has two special
    tokens, has more room than that, so the reranker's view is the one that decides.
    """
    return MODEL_WINDOW - reserved_query_tokens - special_tokens
