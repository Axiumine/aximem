# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Tool Registry for Meta-tools

This module provides a registry system for storing tool metadata and implementations,
enabling the meta-tools.
"""
import logging
import time
from typing import Any

from app.models.tool_registry_models import (
    ToolCategory,
    ToolImplementation,
    ToolMetadata,
    ToolParameter,
)
from app.protocols.metrics_protocol import NO_METRICS, Metrics, ToolOutcome
from app.routes.mcp.tool_errors import tool_outcome

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Central registry for all tools with metadata and implementations"""

    def __init__(self, metrics: Metrics = NO_METRICS) -> None:
        """Initialize an empty tool registry that reports every executed call to ``metrics``"""
        self._tools: dict[str, ToolImplementation] = {}
        self._metrics = metrics

    def register(
        self,
        name: str,
        category: ToolCategory,
        description: str,
        parameters: list[ToolParameter],
        returns: str,
        implementation: Any,  # Callable[..., Awaitable[Any]]
        examples: list[str] | None = None,
        tags: list[str] | None = None,
        mutates: bool = False,
    ) -> None:
        """Register a tool with its metadata and implementation

        Args:
            name: Unique tool name
            category: Tool category for organization
            description: Brief description of what the tool does
            parameters: List of parameter metadata
            returns: Description of return value
            implementation: Async callable that implements the tool
            examples: Example usage strings
            tags: Tags for categorization
            mutates: Whether this tool mutates state (write operation)
        """
        if name in self._tools:
            logger.warning(f"Tool '{name}' already registered, overwriting")

        metadata = ToolMetadata(
            name=name,
            category=category,
            description=description,
            parameters=parameters,
            returns=returns,
            examples=examples or [],
            tags=tags or [],
            mutates=mutates,
        )

        self._tools[name] = ToolImplementation(
            metadata=metadata,
            implementation=implementation,
        )

        logger.debug(f"Registered tool: {name} (category: {category.value})")

    def get_tool(self, name: str) -> ToolImplementation | None:
        """Retrieve a tool by name

        Args:
            name: Tool name

        Returns:
            ToolImplementation if found, None otherwise
        """
        return self._tools.get(name)

    def list_all_tools(self) -> list[ToolMetadata]:
        """List all registered tools

        Returns:
            List of all tool metadata
        """
        return [impl.metadata for impl in self._tools.values()]

    def list_categories(self) -> dict[str, int]:
        """List all categories with tool counts

        Returns:
            Dict mapping category name to count of tools
        """
        categories: dict[str, int] = {}
        for impl in self._tools.values():
            cat_name = impl.metadata.category.value
            categories[cat_name] = categories.get(cat_name, 0) + 1
        return categories

    def tool_exists(self, name: str) -> bool:
        """Check if a tool is registered

        Args:
            name: Tool name

        Returns:
            True if tool exists, False otherwise
        """
        return name in self._tools

    def get_permitted_tools(self, permitted: set[str]) -> list[ToolMetadata]:
        """List tools filtered to only those in the permitted set.

        Args:
            permitted: Set of permitted tool names

        Returns:
            List of tool metadata for permitted tools
        """
        return [
            impl.metadata
            for impl in self._tools.values()
            if impl.metadata.name in permitted
        ]

    def get_permitted_by_category(self, category: ToolCategory, permitted: set[str]) -> list[ToolMetadata]:
        """List tools filtered by category AND permitted set.

        ``ToolCategory.LINKING`` is a cross-cutting filter: link tools are registered under
        the category that owns them (memory) and carry the "linking" tag, so
        that category selects by tag instead.

        Args:
            category: Category to filter by
            permitted: Set of permitted tool names

        Returns:
            List of tool metadata matching both filters
        """
        if category == ToolCategory.LINKING:
            return [
                impl.metadata
                for impl in self._tools.values()
                if category.value in impl.metadata.tags and impl.metadata.name in permitted
            ]
        return [
            impl.metadata
            for impl in self._tools.values()
            if impl.metadata.category == category and impl.metadata.name in permitted
        ]

    def get_permitted_categories(self, permitted: set[str]) -> dict[str, int]:
        """List categories with counts, filtered to permitted tools only.

        Args:
            permitted: Set of permitted tool names

        Returns:
            Dict mapping category name to count of permitted tools
        """
        categories: dict[str, int] = {}
        for impl in self._tools.values():
            if impl.metadata.name in permitted:
                cat_name = impl.metadata.category.value
                categories[cat_name] = categories.get(cat_name, 0) + 1
        return categories

    def is_permitted(self, name: str, permitted: set[str]) -> bool:
        """Check if a tool exists and is in the permitted set.

        Args:
            name: Tool name
            permitted: Set of permitted tool names

        Returns:
            True if tool exists and is permitted
        """
        return name in self._tools and name in permitted

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        **context: Any,
    ) -> Any:
        """Execute a tool by name with provided arguments

        Args:
            name: Tool name
            arguments: Dictionary of arguments to pass to tool
            **context: Additional context to pass (e.g., user_id)

        Returns:
            Tool execution result

        Raises:
            ValueError: If tool not found
            Exception: Any exception raised by tool implementation
        """
        tool = self.get_tool(name)
        if not tool:
            raise ValueError(f"Tool {name!r} not found in registry")

        logger.debug("Executing tool: %r with args: %r", name, list(arguments.keys()))

        # Counted under the registered name only: a name that is not registered raised above and is never a label
        started = time.perf_counter()
        try:
            # Execute the tool implementation with arguments and context
            result = await tool.implementation(**arguments, **context)
            logger.debug("Tool %r executed successfully", name)
        except Exception as e:
            self._metrics.tool_call(tool.metadata.name, tool_outcome(e), time.perf_counter() - started)
            logger.exception(
                "Tool %r execution failed: %r", name, e,  # noqa: TRY401 - tests pin this text
            )
            raise
        self._metrics.tool_call(tool.metadata.name, ToolOutcome.OK, time.perf_counter() - started)
        return result
