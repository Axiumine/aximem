# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    StringConstraints,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from app.config.settings import settings

# Write-time rules for request models (MemoryCreate, MemoryUpdate, MemoryQueryRequest).
#
# They are attached to the *types* of the request fields rather than to validators so
# that the Memory response model, which re-declares those fields as plain types, never
# enforces them: rows stored under an older or looser rule must stay readable.
#
# Violations raise PydanticCustomError instead of ValueError: the message stays clean
# ("title cannot be empty ...", no "Value error, " prefix) and the error context holds
# plain values, whereas a ValueError puts the exception object there, which cannot be
# serialised by anything that returns ``e.errors()`` to a client.


def _reject_blank(value: str, info: ValidationInfo) -> str:
    """Reject text that is empty after trimming; the value itself is kept verbatim"""
    if not value.strip():
        raise PydanticCustomError(
            "blank_text",
            "{field} cannot be empty or whitespace only",
            {"field": info.field_name},
        )
    return value


def _reject_unencodable(value: Any, info: ValidationInfo) -> Any:
    """Reject strings that cannot be encoded as UTF-8, such as a lone surrogate.

    json.loads accepts escapes like "\\ud83d" and a bare str is passed through
    unchecked, but the string can neither be encoded for a JSON response nor stored
    safely. Runs before pydantic's own str validation so the outcome does not depend
    on whether a length constraint happens to make pydantic decode the value.
    """
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise PydanticCustomError(
                "unencodable_text",
                "{field} contains characters that cannot be encoded as UTF-8 (for example a lone surrogate)",
                {"field": info.field_name},
            ) from None
    return value


# Text that must carry content: blank values pass min_length=1 but are meaningless. The
# length constraints live in the type, ahead of the validators, so pydantic applies them
# to the str schema itself and keeps its usual "String should have at most N characters"
# errors even when the field is Optional.
_Title = Annotated[
    str,
    StringConstraints(min_length=1, max_length=settings.MEMORY_TITLE_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
    AfterValidator(_reject_blank),
]
_Content = Annotated[
    str,
    StringConstraints(min_length=1, max_length=settings.MEMORY_CONTENT_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
    AfterValidator(_reject_blank),
]
_Context = Annotated[
    str,
    StringConstraints(min_length=1, max_length=settings.MEMORY_CONTEXT_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
    AfterValidator(_reject_blank),
]
# A search query and the reason given with it go through the embedder and the reranker, whose cost grows with
# their length: they are bounded like every other text field (settings MEMORY_QUERY_MAX_LENGTH and
# MEMORY_QUERY_CONTEXT_MAX_LENGTH).
_Query = Annotated[
    str,
    StringConstraints(min_length=1, max_length=settings.MEMORY_QUERY_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
    AfterValidator(_reject_blank),
]
_QueryContext = Annotated[
    str,
    StringConstraints(min_length=1, max_length=settings.MEMORY_QUERY_CONTEXT_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]
_ObsoleteReason = Annotated[
    str,
    StringConstraints(min_length=1, max_length=settings.MEMORY_OBSOLETE_REASON_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
    AfterValidator(_reject_blank),
]

# List items are trimmed before the cap is checked so that padding does not count towards
# it. The cap also bounds the text that query_memory token-counts for every search hit.
# The constraints come before the BeforeValidator on purpose: pydantic applies them to the
# str schema only when they precede the validator that wraps it.
_Keyword = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=settings.MEMORY_KEYWORD_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]
_Tag = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=settings.MEMORY_TAG_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]
_SourceFile = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=settings.MEMORY_SOURCE_FILE_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]

# The project scope is a free-form label chosen by the caller. It is trimmed and bounded in length;
# an update may also pass an empty label to clear the scope.
SCOPE_MAX_LENGTH = 500
_Scope = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=SCOPE_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]
_ScopeOrClear = Annotated[
    str,
    StringConstraints(strip_whitespace=True, max_length=SCOPE_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]

# The key of a living note: a name the caller chooses, trimmed, never blank. Saving again under the
# same project and key makes the new memory the live one and keeps the earlier ones as obsolete
# history.
KEY_MAX_LENGTH = 200
_Key = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=KEY_MAX_LENGTH),
    BeforeValidator(_reject_unencodable),
]


class _ScopeHolder(BaseModel):
    project: _Scope


class _ReasonHolder(BaseModel):
    reason: _ObsoleteReason


def clean_scope(project: str | None) -> str | None:
    """The trimmed project scope label, or None when there is no scope

    Applies the same rules as the ``project`` field of the request models, for the paths that
    take the label as a plain argument (listing, targeted rebuild), so one scope never reads
    as two spellings.

    Raises:
        ValueError: If the label is blank, longer than SCOPE_MAX_LENGTH or cannot be stored
    """
    if project is None:
        return None
    try:
        return _ScopeHolder(project=project).project
    except ValidationError as exc:
        error = exc.errors()[0]
        if error["type"] == "unencodable_text":
            raise ValueError(error["msg"]) from None
        raise ValueError(f"project: {error['msg']}") from None

def clean_obsolete_reason(reason: Any) -> str:
    """The reason a memory is marked obsolete, if it is text that can be stored and shown

    A reason that is not a string, is blank, is longer than MEMORY_OBSOLETE_REASON_MAX_LENGTH or cannot be
    encoded as UTF-8 would be stored as it is and then either make every read of the memory fail (a number or
    an object) or be returned with every read (a multi-megabyte text).

    Raises:
        ValueError: If the reason cannot be stored
    """
    try:
        return _ReasonHolder(reason=reason).reason
    except ValidationError as exc:
        error = exc.errors()[0]
        if error["type"] == "unencodable_text":
            raise ValueError(error["msg"]) from None
        raise ValueError(f"reason: {error['msg']}") from None


# Values accepted for sorting memory listings (same sets as the REST list endpoint)
VALID_SORT_BY: tuple[str, ...] = ("created_at", "updated_at", "importance")
VALID_SORT_ORDER: tuple[str, ...] = ("asc", "desc")


class MemoryCreate(BaseModel):
    """Request model for creating a memory

    Follows atomic memory principles (Zettlekasten)
    - ONE concept per memory (easily titled, understood at first glance)
    - for detailed analysis of more than about 1,200 characters of technical text, split it into
      several atomic memories
    and link them

    Examples:
        Good (atomic): "TTS engine preferences: XTTS-v2"
        Bad (mega): "Complete TTS evaluation with all pros/cons/results"
    """
    title: _Title = Field(
        ...,
        description=(
            "Concise, scannable title (5-50 words). Examples: 'Python QueueHandler prevents asyncio blocking', 'TTS preference: "
            "XTTS-v2'"
        ),
    )
    content: _Content = Field(
        ...,
        description=(
            "ONE concept, self-contained: about 1,200 characters of technical text is the most the "
            "search models read. Split anything longer into several linked memories: the server refuses "
            "a memory over the token limit it states in its instructions."
        ),
    )
    context: str = Field(
        ...,
        max_length=settings.MEMORY_CONTEXT_MAX_LENGTH,
        description=(
            "WHY this matters, HOW it relates to other concepts, WHAT implications. Enables intelligent auto-linking and semantic "
            "retrieval."
        ),
    )
    keywords: list[_Keyword] = Field(
        ...,
        max_length=settings.MEMORY_KEYWORDS_MAX_COUNT,
        description="Search terms for semantic discovery (e.g., 'python', 'asyncio', 'logging'). Max 10.",
    )
    tags: list[_Tag] = Field(
        ...,
        max_length=settings.MEMORY_TAGS_MAX_COUNT,
        description="Categories for grouping memories (e.g., 'pattern', 'decision', 'bug-fix'). Max 10.",
    )
    importance: int = Field(
        7,
        ge=1,
        le=10,
        description=(
            "Importance 1-10 (default 7): 9-10=personal facts/foundational patterns, 8-9=critical solutions/decisions, 7-8=useful "
            "patterns/preferences, 6-7=milestones/solutions, <6=discourage."
        ),
    )
    project: _Scope | None = Field(
        default=None,
        description=(
            "Optional free-form scope label (max 500 characters), created on first use. "
            "Enables 'show memories for scope X' filtering."
        ),
    )
    key: _Key | None = Field(
        default=None,
        description=(
            f"Optional name of a living note (max {KEY_MAX_LENGTH} characters). Saving again with the same project and key "
            "stores the new memory as the live one and marks the earlier one obsolete "
            "(superseded_by), which keeps the history."
        ),
    )

    # Provenance tracking fields (optional) - for tracing AI-generated content
    source_repo: str | None = Field(
        default=None,
        max_length=200,
        description="Repository/project source (e.g., 'owner/repo')",
    )
    source_files: list[_SourceFile] | None = Field(
        default=None,
        max_length=settings.MEMORY_SOURCE_FILES_MAX_COUNT,
        description="Files that informed this memory (JSON list of paths)",
    )
    source_url: str | None = Field(
        default=None,
        max_length=2048,
        description="URL to original source material",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Encoding confidence score (0.0-1.0)",
    )
    encoding_agent: str | None = Field(
        default=None,
        max_length=100,
        description="Agent/process that created this memory",
    )
    encoding_version: str | None = Field(
        default=None,
        max_length=50,
        description="Version of encoding process/prompt",
    )
    agent_id: str | None = Field(
        default=None,
        max_length=100,
        description="Agent identity (e.g., 'CodeAgentUltra')",
    )
    agent_version: str | None = Field(
        default=None,
        max_length=50,
        description="Agent version (e.g., '1.0')",
    )
    agent_model: str | None = Field(
        default=None,
        max_length=100,
        description="LLM model used (e.g., 'claude-sonnet-4-6')",
    )

    @field_validator("keywords", "tags")
    @classmethod
    def validate_lists(cls, v: list[str]) -> list[str]:
        """Ensure the list doesn't contain empty strings

        The maximum count is enforced by the field's max_length, which is checked first.
        """
        return [item.strip() for item in v if item.strip()]

    @field_validator("source_files")
    @classmethod
    def validate_source_files(cls, v: list[str] | None) -> list[str] | None:
        """Clean empty strings from source_files list"""
        if v is None:
            return None
        return [item.strip() for item in v if item.strip()]

class MemoryUpdate(BaseModel):
    """Request model for updating a memory"""
    title: _Title | None = Field(
        None,
        description="New title (5-50 words, scannable). Unchanged if null.",
    )
    content: _Content | None = Field(
        None,
        description="New content (ONE concept, about 1,200 characters of technical text at most). Unchanged if null.",
    )
    context: _Context | None = Field(
        None,
        description="New context (WHY/HOW/WHAT for auto-linking). Unchanged if null.",
    )
    keywords: list[_Keyword] | None = Field(
        None,
        max_length=settings.MEMORY_KEYWORDS_MAX_COUNT,
        description="New search terms (max 10). Replaces existing if provided, unchanged if null.",
    )
    tags: list[_Tag] | None = Field(
        None,
        max_length=settings.MEMORY_TAGS_MAX_COUNT,
        description="New categories (max 10). Replaces existing if provided, unchanged if null.",
    )
    importance: int | None = Field(
        None,
        ge=1,
        le=10,
        description=(
            "New importance 1-10: 9-10=personal/foundational, 8-9=critical, 7-8=useful, 6-7=milestones, <6=discourage. Unchanged if "
            "null."
        ),
    )
    project: _ScopeOrClear | None = Field(
        None,
        description="New scope label. Replaces the existing one if provided, an empty string clears it, unchanged if null.",
    )

    # Provenance tracking fields (optional) - for tracing AI-generated content
    source_repo: str | None = Field(
        None,
        max_length=200,
        description="New repository/project source. Unchanged if null.",
    )
    source_files: list[_SourceFile] | None = Field(
        None,
        max_length=settings.MEMORY_SOURCE_FILES_MAX_COUNT,
        description="New source files list. Replaces existing if provided, unchanged if null.",
    )
    source_url: str | None = Field(
        None,
        max_length=2048,
        description="New URL to source material. Unchanged if null.",
    )
    confidence: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="New encoding confidence score (0.0-1.0). Unchanged if null.",
    )
    encoding_agent: str | None = Field(
        None,
        max_length=100,
        description="New agent/process identifier. Unchanged if null.",
    )
    encoding_version: str | None = Field(
        None,
        max_length=50,
        description="New encoding process version. Unchanged if null.",
    )
    agent_id: str | None = Field(
        None,
        max_length=100,
        description="New agent identity. Unchanged if null.",
    )
    agent_version: str | None = Field(
        None,
        max_length=50,
        description="New agent version. Unchanged if null.",
    )
    agent_model: str | None = Field(
        None,
        max_length=100,
        description="New LLM model. Unchanged if null.",
    )

    @model_validator(mode="before")
    @classmethod
    def ignore_null_fields(cls, data: Any) -> Any:
        """Treat null as omitted for every caller, including REST and direct service calls.

        Every field is documented as "Unchanged if null". Dropping the key keeps it out of
        model_fields_set, so exclude_unset never turns a null into a column write.
        """
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value is not None}
        return data

    @field_validator("keywords", "tags")
    @classmethod
    def validate_lists(cls, v: list[str]) -> list[str]:
        """Ensure the list doesn't contain empty strings

        The maximum count is enforced by the field's max_length, which is checked first.
        """
        return [item.strip() for item in v if item.strip()]

    @field_validator("source_files")
    @classmethod
    def validate_source_files(cls, v: list[str]) -> list[str]:
        """Clean empty strings from source_files list"""
        return [item.strip() for item in v if item.strip()]

class Memory(MemoryCreate):
    id: UUID
    # Limits apply when a memory is written, not when it is read: the settings behind them
    # can be lowered after data was stored, and older versions accepted blank text. The
    # request fields that carry a write-time rule are therefore re-declared as plain types.
    title: str = Field(..., description=MemoryCreate.model_fields["title"].description)
    content: str = Field(..., description=MemoryCreate.model_fields["content"].description)
    context: str = Field(..., description=MemoryCreate.model_fields["context"].description)
    keywords: list[str] = Field(..., description=MemoryCreate.model_fields["keywords"].description)
    tags: list[str] = Field(..., description=MemoryCreate.model_fields["tags"].description)
    source_files: list[str] | None = Field(
        default=None,
        description=MemoryCreate.model_fields["source_files"].description,
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC), frozen=True)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    # A plain str: stored scopes are read back as they are, whatever rule applied when written
    project: str | None = Field(default=None, description=MemoryCreate.model_fields["project"].description)
    key: str | None = Field(default=None, description=MemoryCreate.model_fields["key"].description)
    linked_memory_ids: list[UUID] = Field(default_factory=list)

    # Lifecycle management fields
    is_obsolete: bool = Field(default=False, description="Whether this memory has been marked obsolete")
    obsolete_reason: str | None = Field(default=None, description="Reason why this memory was marked obsolete")
    superseded_by: UUID | None = Field(default=None, description="ID of memory that supersedes this one")
    obsoleted_at: datetime | None = Field(default=None, description="When this memory was marked obsolete")


class KeyVersion(BaseModel):
    """One version of a living note: a memory saved under its key, live or obsolete"""
    id: UUID
    title: str
    created_at: datetime
    is_obsolete: bool
    superseded_by: UUID | None = Field(default=None, description="ID of the memory that replaced this version")


class MemoryDetail(Memory):
    """A memory with the versions of its key: the answer of get_memory"""
    history: list[KeyVersion] = Field(
        default_factory=list,
        description=(
            "The versions saved under this memory's project and key, oldest first (the newest ones "
            "when there are more than the limit); empty for a memory without a key"
        ),
    )
    history_total: int = Field(default=0, description="How many versions the key has in all")


class MemorySummary(BaseModel):
    """Lightweight memory summary for list views"""
    id: UUID
    title: str
    keywords: list[str]
    tags: list[str]
    importance: int
    created_at: datetime
    updated_at: datetime
    similarity: float | None = Field(
        default=None,
        description="Cosine similarity to the new memory when returned by create_memory",
    )


class MemoryScore(BaseModel):
    """Retrieval score for one primary memory, aligned by index with primary_memories"""

    memory_id: UUID
    similarity: float = Field(..., description="Cosine similarity to the query embedding")
    rerank_score: float | None = Field(
        default=None,
        description="Cross-encoder score when RERANKING_ENABLED, else null",
    )


class ObsoleteMatch(BaseModel):
    """Obsolete memory whose embedding is at or above OBSOLETE_WARNING_THRESHOLD"""

    id: UUID
    title: str
    similarity: float
    obsolete_reason: str | None = None
    superseded_by: UUID | None = None
    obsoleted_at: datetime | None = None
    project: str | None = None


class MemoryCreateResponse(BaseModel):
    """Lightweight response information to confirm memory creation"""
    id: UUID
    title: str
    linked_memory_ids: list[UUID] = Field(default_factory=list)
    project: str | None = None
    key: str | None = Field(default=None, description="The key the memory was saved under, if any")
    superseded_by: UUID | None = Field(
        default=None,
        description=(
            "Set only when another save under the same project and key came in at the same time with a later id: this "
            "memory is then already an obsolete version, replaced by that one (nothing is lost, see get_memory)"
        ),
    )
    similar_memories: list[MemorySummary] = Field(
        default_factory=list,
        description="Summaries of similar memories that were auto-linked for review",
    )
    obsolete_matches: list[ObsoleteMatch] = Field(
        default_factory=list,
        description=(
            "Obsolete memories at or above OBSOLETE_WARNING_THRESHOLD when OBSOLETE_WARNING_ENABLED; "
            "always [] when OBSOLETE_WARNING_ENABLED is false; check superseded_by before keeping this memory"
        ),
    )


class MemoryListResponse(BaseModel):
    """Paginated list of memories for REST API"""
    memories: list[Memory]
    total: int = Field(..., description="Total count of memories matching filters")
    limit: int = Field(..., description="Maximum results per page")
    offset: int = Field(..., description="Number of results skipped")

class MemoryQueryRequest(BaseModel):
    """Request model for querying memories"""
    query: _Query = Field(
        ...,
        description=(
            "A short phrase, under ~50 words, e.g. 'Python logging best practices'. A longer query "
            "is cut: the models read a limited window of tokens, the reranker often far fewer, and "
            "the response says how much was read (query_cut)"
        ),
    )
    query_context: _QueryContext = Field(
        ...,
        description="One sentence on why you are searching for this information (it is cut first when the reranker has little room)",
    )
    k: int = Field(
        3,
        ge=1,
        le=20,
        description="Number of top semantic matches to return (primary results)",
    )
    include_links: int = Field(
        1,
        ge=0,
        le=5,
        description="Include the memories linked to each match, one hop away (0 = none, any other value = on). Recommended: 0-1.",
    )
    token_context_threshold: int | None = Field(
        None,
        ge=4000,
        le=25000,
        description=(
            "Max tokens before truncating results. Can only lower the server's MEMORY_TOKEN_BUDGET, "
            "which is used when omitted"
        ),
    )
    max_links_per_primary: int = Field(
        5,
        ge=0,
        le=10,
        description="Max linked memories per primary result (controls context expansion)",
    )
    importance_threshold: int | None = Field(
        None,
        ge=1,
        le=10,
        description="Filter out memories below this importance (e.g., 7=only important memories)",
    )
    project: _Scope | None = Field(
        None,
        description="Filter results to one scope label (scoped search within a project context)",
    )
    strict_project_filter: bool = Field(
        False,
        description="Opt out flag to exclude memories from being retrieved from outside of the project",
    )

class LinkedMemory(BaseModel):
    """Memory with linked context"""
    memory: Memory
    link_source_id: UUID = Field(..., description="ID of memory this is linked from")

class QueryReading(BaseModel):
    """How much of a query each step of the search read, in tokens of the embedder's tokenizer.

    The embedder and the reranker read a fixed window of tokens and drop the rest. A count is of the
    query itself, not of the reason (``query_context``) that is added to it for the reranker, which
    is cut first.
    """

    query_tokens: int = Field(..., description="Tokens in the query")
    embedder_read: int = Field(
        ...,
        description=(
            "Tokens of the query that vector search read (at most the embedder's window less its "
            "special tokens and its query prefix)"
        ),
    )
    reranker_read: int | None = Field(
        default=None,
        description=(
            "The fewest tokens of the query that the reranker read in any of its pairs (a long "
            "memory leaves it less room); null when nothing was reranked or the reranker cannot say"
        ),
    )
    keyword_read: int | None = Field(
        default=None,
        description=(
            "Words of the query that keyword search read (it has no window, so all of them); null "
            "when keyword search is off"
        ),
    )

    @property
    def was_cut(self) -> bool:
        """Whether a step with a window (vector search, the reranker) read fewer tokens than the
        query has."""
        return self.embedder_read < self.query_tokens or (
            self.reranker_read is not None and self.reranker_read < self.query_tokens
        )


class QueryCut(QueryReading):
    """A query that was longer than the models read: the counts and a plain warning (``query_cut``
    of a query result)."""

    warning: str = Field(..., description="What was cut and what to do instead")


@dataclass(frozen=True)
class ScoredSearch:
    """What a repository search finds: the scored memories, best first, and what was read of the
    query.

    ``reading`` is None when the embedder cannot count tokens (a remote provider), so nothing can be
    said about the query.
    """

    results: list[tuple[Memory, MemoryScore]]
    reading: QueryReading | None = None


class MemoryQueryResult(BaseModel):
    """Response Model for memory query"""
    query: str
    primary_memories: list[Memory]
    linked_memories: list[LinkedMemory] = Field(default_factory=list)
    scores: list[MemoryScore] = Field(
        default_factory=list,
        description="One entry per primary memory, same order",
    )
    total_count: int
    token_count: int
    truncated: bool = Field(
        False,
        description="Whether results were dropped due to the token budget or the maximum memory count",
    )
    query_cut: QueryCut | None = Field(
        default=None,
        description=(
            "Set only when the query was longer than the models read: how many of its tokens each "
            "step read, and a warning. Null otherwise. Unrelated to truncated, which is about "
            "results"
        ),
    )

class MemoryLinkRequest(BaseModel):
    """Request model for linking memories"""
    memory_id: UUID = Field(..., description="Source memory ID")
    related_ids: list[UUID] = Field(
        ...,
        min_length=1,
        max_length=settings.MEMORY_LINKS_MAX_PER_REQUEST,
        description="Target memory IDs to link",
    )

    @field_validator("related_ids")
    @classmethod
    def validate_related_ids(cls, v: list[UUID], info: ValidationInfo) -> list[UUID]:
        """Ensure memory is not linking to itself"""
        if "memory_id" in info.data and info.data["memory_id"] in v:
            raise ValueError("Cannot link memory to itself")
        return v
