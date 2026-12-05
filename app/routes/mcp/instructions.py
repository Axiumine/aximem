# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The server instructions: what a client tells its model about this server when it connects.

MCP lets a server send a short text with its ``initialize`` answer, and clients that show it put it in front of the
model next to the tool list. Aximem has three meta-tools and the operations behind them are not tools of their own,
so the text says what the model cannot guess from the tool names: when to look something up, and how to save.
The tool descriptions stay the place for argument-level detail.
"""
from app.config.settings import settings

SERVER_INSTRUCTIONS = f"""\
Aximem is a memory server. All of its operations go through three meta-tools: discover_aximem_tools lists them, \
how_to_use_aximem_tool gives the arguments of one, and execute_aximem_tool(tool_name, arguments) runs one.

When to look something up: before you start work on a topic, run query_memory with a query that names the topic, a \
query_context that says why you ask, and the project (the name of the repository or project folder). Read what it \
returns before you plan.

How to save: run create_memory, one concept per memory, always with a project. Give a short title, the content (at most \
{settings.MEMORY_CONTENT_MAX_LENGTH:,} characters; split anything longer into several memories), a context that says why \
it matters, keywords, tags and an importance from 1 to 10.

To change what you saved: update_memory edits a memory by its id; mark_memory_obsolete retires one, and superseded_by \
names the memory that replaces it. query_memory never returns an obsolete memory.

For a note that you will rewrite over time, save it with a key, a stable name of your own: create_memory with the same \
project and key stores the new text as the live memory and marks the previous one obsolete, which keeps the history. \
Read it back with query_memory; get_memory lists the versions. update_memory cannot change a key.

Never save secrets, passwords or tokens.\
"""
