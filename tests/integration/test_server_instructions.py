# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The server instructions are what a client shows its model when it connects, so they must stay true.

The text names tools and arguments. A rename of a tool, or a tool that leaves the catalogue, would leave the model with an
instruction that cannot be followed, and nothing else would notice: the text is prose. These tests tie every name in it to
the tools that the production server registers (the three meta-tools, and the memory tools behind them).
"""
import re
from types import SimpleNamespace

import main
from app.config.settings import settings
from app.routes.mcp.instructions import SERVER_INSTRUCTIONS
from app.routes.mcp.tool_adapters import create_memory_adapters
from app.routes.mcp.tool_metadata_registry import register_memory_tools_metadata
from app.routes.mcp.tool_registry import ToolRegistry

# A name made of lower-case words joined by underscores: a tool or an argument, as the instructions write them
NAME = re.compile(r"\b[a-z]+(?:_[a-z]+)+\b")


def memory_registry() -> ToolRegistry:
    registry = ToolRegistry()
    register_memory_tools_metadata(registry, create_memory_adapters(SimpleNamespace(), SimpleNamespace()))
    return registry


def test_the_production_server_sends_the_instructions():
    assert main.mcp.instructions == SERVER_INSTRUCTIONS


async def test_the_instructions_name_the_three_meta_tools_the_server_registers():
    meta_tools = {tool.name for tool in await main.mcp.list_tools()}

    assert meta_tools == {"discover_aximem_tools", "how_to_use_aximem_tool", "execute_aximem_tool"}
    assert meta_tools <= set(NAME.findall(SERVER_INSTRUCTIONS))


async def test_every_name_in_the_instructions_is_a_meta_tool_a_memory_tool_or_one_of_their_arguments():
    registry = memory_registry()
    meta_tools = await main.mcp.list_tools()
    known = {tool.name for tool in meta_tools}
    known |= {argument for tool in meta_tools for argument in tool.parameters["properties"]}
    known |= {tool.name for tool in registry.list_all_tools()}
    known |= {parameter.name for tool in registry.list_all_tools() for parameter in tool.parameters}

    assert set(NAME.findall(SERVER_INSTRUCTIONS)) <= known


def test_the_instructions_name_the_memory_tools_that_look_up_save_and_change():
    for tool in ("query_memory", "create_memory", "update_memory", "mark_memory_obsolete"):
        assert tool in SERVER_INSTRUCTIONS
        assert tool in {registered.name for registered in memory_registry().list_all_tools()}


def test_the_instructions_say_when_to_look_up_and_how_to_save():
    assert "before you start work on a topic" in SERVER_INSTRUCTIONS
    assert "one concept per memory, always with a project" in SERVER_INSTRUCTIONS


def test_the_instructions_say_how_to_keep_a_living_note_and_that_a_key_cannot_be_updated():
    assert "save it with a key" in SERVER_INSTRUCTIONS
    assert "create_memory with the same project and key stores the new text as the live memory" in SERVER_INSTRUCTIONS
    assert "get_memory lists the versions" in SERVER_INSTRUCTIONS
    assert "update_memory cannot change a key" in SERVER_INSTRUCTIONS
    assert "key" in {parameter.name for tool in memory_registry().list_all_tools() for parameter in tool.parameters}
    assert "key" not in {
        parameter.name for tool in memory_registry().list_all_tools() if tool.name == "update_memory" for parameter in tool.parameters
    }


def test_the_content_limit_in_the_instructions_is_the_one_the_server_enforces():
    assert f"at most {settings.MEMORY_CONTENT_MAX_LENGTH:,} characters" in SERVER_INSTRUCTIONS
