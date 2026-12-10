# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The server instructions: what a client tells its model about this server when it connects.

MCP lets a server send a short text with its ``initialize`` answer, and clients that show it put it
in front of the model next to the tool list. Aximem has three meta-tools and the operations behind
them are not tools of their own, so the text says what the model cannot guess from the tool names:
how to ask (a short query, the reason apart), how much one memory may hold (what the search models
read) and how to save. The tool descriptions stay the place for argument-level detail, and the two
must agree: ``tests/integration/test_server_instructions.py`` ties them together.
"""
from app.routes.mcp.size_limit_text import size_advice
from app.utils.token_window import MemorySizeLimit


def server_instructions(size_limit: MemorySizeLimit) -> str:
    """The text the server sends with its ``initialize`` answer.

    ``size_limit`` is the limit the memory repository enforces on every save. It depends on the tokenizers the
    server holds, which are known only once the models have loaded, so the text is built then and not when this
    module is imported.
    """
    return f"""\
Aximem is a memory server. All of its operations go through three meta-tools: \
discover_aximem_tools lists them, how_to_use_aximem_tool gives the arguments of one, and \
execute_aximem_tool(tool_name, arguments) runs one.

When to look something up: before you start work on a topic, run query_memory. Make the query a \
short phrase, under ~50 words, that names the topic (an exact name such as an issue number, a \
host or an id is found as well as a paraphrase), put the reason you ask in one sentence in \
query_context, and give the project (the name of the repository or project folder). A longer \
query is cut: the answer then has query_cut, which says how much was read, so ask again with a \
shorter query. Read what it returns before you plan.

How to save: run create_memory, one concept per memory, always with a project. Give a short \
title, the content, a context that says why it matters, keywords, tags and an importance from 1 \
to 10. {size_advice(size_limit)}

To change what you saved: update_memory edits a memory by its id; mark_memory_obsolete retires \
one, and superseded_by names the memory that replaces it. query_memory never returns an obsolete \
memory.

For a note that you will rewrite over time, save it with a key, a stable name of your own: \
create_memory with the same project and key stores the new text as the live memory and marks the \
previous one obsolete, which keeps the history. The size limit applies to every version. Read it \
back with query_memory; get_memory lists the versions. update_memory cannot change a key.

Never save secrets, passwords or tokens.\
"""
