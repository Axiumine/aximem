# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""How the size limit of a memory is told to a client: the one wording that the server
instructions and the descriptions of ``create_memory`` and ``update_memory`` share.

The text is built from the ``MemorySizeLimit`` that the memory repository enforces, once the
models have loaded (the limit depends on which tokenizers the server holds), so the number a
client reads is the number a save is held to.
"""
from app.utils.token_window import MemorySizeLimit, tokenizer_of


def refusal_clause(limit: MemorySizeLimit) -> str:
    """What the server refuses, in a few words: ``a memory over 444 tokens, counted with the
    reranker's tokenizer, is refused`` (the number is the one of the model that decides), or that
    there is no token limit and only the character limits of each field apply."""
    decisive = limit.decisive
    if decisive is None:
        return "this server has no token limit, only the character limits of each field apply"
    model, tokens = decisive
    return f"a memory over {tokens} tokens, counted with {tokenizer_of(model)}, is refused"


def size_advice(limit: MemorySizeLimit) -> str:
    """The sentence of the server instructions about the size of a memory and what to do with a
    longer one."""
    decisive = limit.decisive
    if decisive is None:
        return (
            "This server has no token limit, only the character limits of each field apply, "
            "but the search models read a fixed window of tokens and drop the rest: keep one "
            "concept to about 1,200 characters of technical text and split a longer note into "
            "several memories, one concept each, tied together with link_memories."
        )
    model, tokens = decisive
    return (
        f"A memory may have at most {tokens} tokens, counted with {tokenizer_of(model)}, "
        "which is about 1,200 characters of technical text, so a longer memory is refused, "
        "never cut: split it into several memories, one concept each, and tie them together "
        "with link_memories."
    )
