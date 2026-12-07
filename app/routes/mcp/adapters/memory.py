# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

"""Memory tool adapters: wrap MemoryService calls as registry-compatible callables."""

import logging
from collections.abc import Callable
from functools import partial
from typing import Any, cast

from fastmcp import Context
from fastmcp.exceptions import ToolError

from app.middleware.auth import get_tenant_from_auth
from app.models.memory_models import (
    Memory,
    MemoryCreate,
    MemoryCreateResponse,
    MemoryDetail,
    MemoryQueryRequest,
    MemoryQueryResult,
    MemoryUpdate,
)
from app.routes.mcp.adapters.arguments import (
    clamp_int,
    clamp_optional_int,
    coerce_bool,
    coerce_int,
    coerce_optional_memory_id,
    coerce_optional_memory_ids,
    coerce_str_list,
    reject_unknown_args,
)
from app.routes.mcp.adapters.memory_arguments import (
    LINK_SPEC,
    UNLINK_SPEC,
    check_importance_min,
    parse_created_since,
    resolve_link_arguments,
    resolve_memory_id,
)
from app.routes.mcp.pagination import clamp_list_pagination
from app.services.memory_service import MemoryService
from app.services.re_embedding_service import ReEmbeddingService
from app.utils.pydantic_helper import filter_none_values

logger = logging.getLogger(__name__)

# typing.cast(Memory, value) as a one-argument callable: the services type a missing memory as None, but the repository
# raises NotFoundError instead of returning it. Built here, outside any function, so mutmut makes no mutant of the type.
_as_memory: Callable[[Memory | None], Memory] = partial(cast, Memory)


class MemoryToolAdapters:
    """Wraps memory service methods as registry-compatible callables"""

    def __init__(
        self, memory_service: MemoryService, re_embedding_service: ReEmbeddingService,
    ):
        self.memory_service = memory_service
        self.re_embedding_service = re_embedding_service

    async def create_memory(  # noqa: PLR0913, PLR0917 - tool schema, passed by name
        self,
        title: str,
        content: str,
        context: str,
        keywords: list[str],
        tags: list[str],
        importance: int,
        ctx: Context,
        project: str | None = None,
        key: str | None = None,
        # Provenance tracking fields
        source_repo: str | None = None,
        source_files: list[str] | None = None,
        source_url: str | None = None,
        confidence: float | None = None,
        encoding_agent: str | None = None,
        encoding_version: str | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        agent_model: str | None = None,
    ) -> MemoryCreateResponse:
        """Adapter for create_memory tool"""
        logger.info("MCP Tool Called -> create memory")

        tenant = await get_tenant_from_auth(ctx)

        memory_data = MemoryCreate(
            title=title,
            content=content,
            context=context,
            keywords=keywords,
            tags=tags,
            importance=importance,
            project=project,
            key=key,
            source_repo=source_repo,
            source_files=source_files,
            source_url=source_url,
            confidence=confidence,
            encoding_agent=encoding_agent,
            encoding_version=encoding_version,
            agent_id=agent_id,
            agent_version=agent_version,
            agent_model=agent_model,
        )

        memory, similar_memories = await self.memory_service.create_memory(
            user_id=tenant.id, memory_data=memory_data,
        )
        obsolete_matches = await self.memory_service.find_obsolete_matches(
            user_id=tenant.id,
            memory_id=memory.id,
        )

        logger.info(
            "MCP Tool Call -> create memory completed",
            extra={
                "tenant_id": tenant.id,
                "memory_id": memory.id,
                "linked_memory_ids": memory.linked_memory_ids,
                "similar_memories_count": len(similar_memories),
            },
        )

        return MemoryCreateResponse(
            id=memory.id,
            title=memory.title,
            linked_memory_ids=memory.linked_memory_ids,
            project=memory.project,
            key=memory.key,
            superseded_by=memory.superseded_by,
            similar_memories=similar_memories,
            obsolete_matches=obsolete_matches,
        )

    async def query_memory(
        self,
        query: str,
        query_context: str,
        ctx: Context,
        k: int = 3,
        include_links: bool = True,
        max_links_per_primary: int = 5,
        importance_threshold: int | None = None,
        project: str | None = None,
        strict_project_filter: bool = False,
    ) -> MemoryQueryResult:
        """Adapter for query_memory tool"""
        logger.info(
            "MCP Tool -> query_memory",
            extra={"k": k, "include_links": include_links},
        )

        tenant = await get_tenant_from_auth(ctx)

        k = clamp_int(k, "k", 1, 20)
        importance_threshold = clamp_optional_int(
            importance_threshold, "importance_threshold", 1, 10,
        )

        result = await self.memory_service.query_memory(
            user_id=tenant.id,
            memory_query=MemoryQueryRequest(
                query=query,
                query_context=query_context,
                k=k,
                include_links=include_links,
                max_links_per_primary=max_links_per_primary,
                importance_threshold=importance_threshold,
                project=project,
                strict_project_filter=strict_project_filter,
            ),
        )

        logger.info(
            "MCP Tool -> query memory completed",
            extra={
                "total_memories_returned": result.total_count,
                "token_count": result.token_count,
            },
        )

        return result

    async def update_memory(  # noqa: PLR0913, PLR0917 - tool schema, passed by name
        self,
        ctx: Context,
        memory_id: str | None = None,
        id: str | None = None,  # noqa: A002 - alias that tool callers send by name
        title: str | None = None,
        content: str | None = None,
        context: str | None = None,
        keywords: list[str] | None = None,
        tags: list[str] | None = None,
        importance: int | None = None,
        project: str | None = None,
        # Provenance tracking fields
        source_repo: str | None = None,
        source_files: list[str] | None = None,
        source_url: str | None = None,
        confidence: float | None = None,
        encoding_agent: str | None = None,
        encoding_version: str | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        agent_model: str | None = None,
        **kwargs: Any,
    ) -> Memory:
        """Adapter for update_memory tool"""
        reject_unknown_args("update_memory", kwargs)
        mid = resolve_memory_id("update_memory", memory_id, id)
        logger.info("MCP Tool -> update_memory", extra={"memory_id": mid})

        tenant = await get_tenant_from_auth(ctx)

        updated_dict = filter_none_values(
            title=title,
            content=content,
            context=context,
            keywords=keywords,
            tags=tags,
            importance=clamp_optional_int(importance, "importance", 1, 10),
            project=project,
            source_repo=source_repo,
            source_files=source_files,
            source_url=source_url,
            confidence=confidence,
            encoding_agent=encoding_agent,
            encoding_version=encoding_version,
            agent_id=agent_id,
            agent_version=agent_version,
            agent_model=agent_model,
        )

        updated_memory = MemoryUpdate(**updated_dict)

        refreshed_memory = await self.memory_service.update_memory(
            user_id=tenant.id,
            memory_id=mid,
            updated_memory=updated_memory,
        )

        return _as_memory(refreshed_memory)

    async def link_memories(  # noqa: PLR0913, PLR0917 - tool schema, passed by name
        self,
        ctx: Context,
        memory_id: str | None = None,
        related_ids: list[str] | str | None = None,
        source_id: str | None = None,
        target_id: str | None = None,
        target_ids: list[str] | str | None = None,
        related_id: str | None = None,
        memory_id_1: str | None = None,
        memory_id_2: str | None = None,
        from_id: str | None = None,
        to_id: str | None = None,
        from_memory_id: str | None = None,
        to_memory_id: str | None = None,
        memory_ids: list[str] | None = None,
        ids: list[str] | None = None,
        id: str | None = None,  # noqa: A002 - alias that tool callers send by name
        linked_ids: list[str] | str | None = None,
        related_memory_ids: list[str] | str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Adapter for link_memories tool with alias resilience"""
        reject_unknown_args("link_memories", kwargs)
        src, cleaned_related_ids = resolve_link_arguments(
            LINK_SPEC,
            {
                "memory_ids": memory_ids,
                "ids": ids,
                "memory_id": memory_id,
                "source_id": source_id,
                "from_id": from_id,
                "from_memory_id": from_memory_id,
                "memory_id_1": memory_id_1,
                "id": id,
                "related_ids": related_ids,
                "target_ids": target_ids,
                "target_id": target_id,
                "related_id": related_id,
                "to_id": to_id,
                "to_memory_id": to_memory_id,
                "memory_id_2": memory_id_2,
                "linked_ids": linked_ids,
                "related_memory_ids": related_memory_ids,
            },
        )

        logger.info(
            "MCP Tool -> link_memories",
            extra={"memory_id": src, "related_ids": cleaned_related_ids},
        )

        tenant = await get_tenant_from_auth(ctx)

        links_created = await self.memory_service.link_memories(
            user_id=tenant.id,
            memory_id=src,
            related_ids=cleaned_related_ids,
        )

        logger.info(
            "MCP Tool - memories linked",
            extra={"memory_id": src, "memories_linked": links_created},
        )

        return {"linked_memory_ids": links_created}

    async def unlink_memories(  # noqa: PLR0913, PLR0917 - tool schema, passed by name
        self,
        ctx: Context,
        source_id: str | None = None,
        target_id: str | None = None,
        memory_id: str | None = None,
        related_id: str | None = None,
        related_ids: list[str] | str | None = None,
        target_ids: list[str] | str | None = None,
        memory_ids: list[str] | None = None,
        ids: list[str] | None = None,
        memory_id_1: str | None = None,
        memory_id_2: str | None = None,
        from_id: str | None = None,
        to_id: str | None = None,
        from_memory_id: str | None = None,
        to_memory_id: str | None = None,
        id: str | None = None,  # noqa: A002 - alias that tool callers send by name
        linked_ids: list[str] | str | None = None,
        related_memory_ids: list[str] | str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Adapter for unlink_memories tool with alias resilience"""
        reject_unknown_args("unlink_memories", kwargs)
        src, cleaned_targets = resolve_link_arguments(
            UNLINK_SPEC,
            {
                "memory_ids": memory_ids,
                "ids": ids,
                "source_id": source_id,
                "memory_id": memory_id,
                "from_id": from_id,
                "from_memory_id": from_memory_id,
                "memory_id_1": memory_id_1,
                "id": id,
                "target_id": target_id,
                "related_id": related_id,
                "target_ids": target_ids,
                "related_ids": related_ids,
                "to_id": to_id,
                "to_memory_id": to_memory_id,
                "memory_id_2": memory_id_2,
                "linked_ids": linked_ids,
                "related_memory_ids": related_memory_ids,
            },
        )

        logger.info(
            "MCP Tool -> unlink_memories",
            extra={"source_id": src, "target_ids": cleaned_targets},
        )

        tenant = await get_tenant_from_auth(ctx)

        all_success = True
        for tgt in cleaned_targets:
            success = await self.memory_service.unlink_memories(
                user_id=tenant.id,
                memory_id=src,
                target_id=tgt,
            )
            if not success:
                all_success = False

        logger.info(
            "MCP Tool - memories unlinked",
            extra={"source_id": src, "target_ids": cleaned_targets, "success": all_success},
        )

        return {"success": all_success}

    async def get_memory(
        self,
        ctx: Context,
        memory_id: str | None = None,
        id: str | None = None,  # noqa: A002 - alias that tool callers send by name
        **kwargs: Any,
    ) -> MemoryDetail:
        """Adapter for get_memory tool"""
        reject_unknown_args("get_memory", kwargs)
        mid = resolve_memory_id("get_memory", memory_id, id)
        logger.info("MCP Tool -> get_memory", extra={"memory_id": mid})

        tenant = await get_tenant_from_auth(ctx)

        memory = await self.memory_service.get_memory_detail(user_id=tenant.id, memory_id=mid)

        logger.info(
            "MCP Tool - successfully retrieved memory",
            extra={"memory_id": memory.id, "tenant_id": tenant.id},
        )

        return memory

    async def mark_memory_obsolete(
        self,
        ctx: Context,
        memory_id: str | None = None,
        id: str | None = None,  # noqa: A002 - alias that tool callers send by name
        *,
        reason: str,
        superseded_by: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Adapter for mark_memory_obsolete tool"""
        reject_unknown_args("mark_memory_obsolete", kwargs)
        mid = resolve_memory_id("mark_memory_obsolete", memory_id, id)
        replacement = coerce_optional_memory_id(superseded_by, "superseded_by")
        logger.info("MCP Tool -> mark_memory_obsolete", extra={"memory_id": mid})

        tenant = await get_tenant_from_auth(ctx)

        success = await self.memory_service.mark_memory_obsolete(
            user_id=tenant.id,
            memory_id=mid,
            reason=reason,
            superseded_by=replacement,
        )

        return {"success": success}

    async def unobsolete_memory(
        self,
        ctx: Context,
        memory_id: str | None = None,
        id: str | None = None,  # noqa: A002 - alias that tool callers send by name
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Adapter for unobsolete_memory tool"""
        reject_unknown_args("unobsolete_memory", kwargs)
        mid = resolve_memory_id("unobsolete_memory", memory_id, id)
        logger.info("MCP Tool -> unobsolete_memory", extra={"memory_id": mid})

        tenant = await get_tenant_from_auth(ctx)

        success = await self.memory_service.unobsolete_memory(
            user_id=tenant.id,
            memory_id=mid,
        )

        return {"success": success}

    async def get_recent_memories(
        self,
        ctx: Context,
        limit: int = 10,
        offset: int = 0,
        project: str | None = None,
        include_obsolete: bool = False,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        tags: list[str] | None = None,
        importance_min: int | None = None,
        created_since: str | None = None,
    ) -> dict[str, Any]:
        """Adapter for get_recent_memories tool"""
        tenant = await get_tenant_from_auth(ctx)
        limit, offset = clamp_list_pagination(
            coerce_int(limit, "limit"), coerce_int(offset, "offset"),
        )
        include_obsolete = (
            False if include_obsolete is None
            else coerce_bool(include_obsolete, "include_obsolete")
        )
        tags = coerce_str_list(tags)
        check_importance_min(importance_min)
        since = parse_created_since(created_since)

        logger.info(
            "MCP Tool -> get_recent_memories",
            extra={
                "limit": limit,
                "offset": offset,
                "project": project,
                "include_obsolete": include_obsolete,
                "sort_by": sort_by,
                "sort_order": sort_order,
                "tag_count": len(tags) if tags else 0,
                "importance_min": importance_min,
                "created_since": created_since,
            },
        )

        # Envelope the list in a dict (like the list_* tools) so an empty result keeps
        # an object root: a bare [] carries no MCP structured content and collapses to
        # null on the remote wire. total_count is already computed by the service.
        memories, total_count = await self.memory_service.list_memories(
            user_id=tenant.id,
            limit=limit,
            offset=offset,
            project=project,
            include_obsolete=include_obsolete,
            sort_by=sort_by,
            sort_order=sort_order,
            tags=tags,
            importance_min=importance_min,
            created_since=since,
        )

        return {"memories": memories, "total_count": total_count}

    async def rebuild_embeddings(
        self,
        ctx: Context,
        memory_ids: list[str] | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Adapter for `rebuild_embeddings` MCP tool (issue #39).

        Re-runs the embedding pipeline on a *tenant-scoped* subset of memories
        without ever resetting global vector storage. Designed to refresh
        explicit ids, a single project scope, or all caller-owned memories instead
        of forcing the destructive `--re-embed` full-migration path used by
        `re_embed_all`.

        Returns a structured result so callers can act on partial success:
        `rebuilt_ids`, `skipped_ids`, `failed`.
        """
        wanted_ids = coerce_optional_memory_ids(memory_ids, "memory_ids")

        logger.info(
            "MCP Tool -> rebuild_embeddings",
            extra={
                "memory_ids": wanted_ids,
                "project": project,
            },
        )

        tenant = await get_tenant_from_auth(ctx)
        service = self.re_embedding_service
        try:
            await service.validate_targeted_scope(tenant.id, wanted_ids, project)
        except ValueError as exc:
            raise ToolError(f"VALIDATION_ERROR: {exc}") from exc

        result = await service.rebuild_targeted(
            user_id=tenant.id,
            memory_ids=wanted_ids,
            project=project,
        )
        return {
            "rebuilt_ids": result.rebuilt_ids,
            "skipped_ids": result.skipped_ids,
            "failed": result.failed,
        }


def create_memory_adapters(
    memory_service: MemoryService, re_embedding_service: ReEmbeddingService,
) -> dict[str, Any]:
    """Create all memory tool adapters and return as dict"""
    adapters = MemoryToolAdapters(memory_service, re_embedding_service)
    return {
        "create_memory": adapters.create_memory,
        "query_memory": adapters.query_memory,
        "update_memory": adapters.update_memory,
        "link_memories": adapters.link_memories,
        "unlink_memories": adapters.unlink_memories,
        "get_memory": adapters.get_memory,
        "mark_memory_obsolete": adapters.mark_memory_obsolete,
        "unobsolete_memory": adapters.unobsolete_memory,
        "get_recent_memories": adapters.get_recent_memories,
        "rebuild_embeddings": adapters.rebuild_embeddings,
    }
