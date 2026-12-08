# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Memory creation, updates and obsolescence for the Qdrant memory repository.

Edits and obsolete toggles are compare-and-set writes. The version a writer read is part of the write
itself, so a writer that lost a race changes nothing and Qdrant does not say so: it reads the point back and
looks for the claim token of its write among the tokens the point keeps (later writes add theirs and do not
erase it). When the token is not there it starts again from the new state.
"""
import contextlib
import itertools
import logging
import uuid
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

from app.config.settings import settings
from app.exceptions import (
    AssociationNotFoundError,
    ConflictError,
    InvalidStateTransitionError,
    MemoryTooLongError,
    NotFoundError,
)
from app.models.memory_models import Memory, MemoryCreate, MemoryUpdate
from app.repositories.qdrant.memory_base import MAX_CAS_ATTEMPTS, key_scope
from app.repositories.qdrant.memory_reads import QdrantMemoryReadMixin
from app.repositories.qdrant.payloads import (
    edited_payload,
    memory_from_point,
    memory_payload,
    new_token,
    stamp,
)
from app.repositories.qdrant.schema import Written
from app.repositories.qdrant.store import (
    VERSION_KEY,
    NewPoint,
    Point,
    Scope,
    Where,
    claim_fields,
    equals,
)
from app.utils.embedding_helpers import build_embedding_text, build_memory_text
from app.utils.token_window import memory_token_limit

logger = logging.getLogger(__name__)

# What a version of a living note says when a later save under its key replaces it
KEY_OBSOLETE_REASON = "Replaced by a newer version saved under the same key"


def _conflict(memory_id: UUID) -> ConflictError:
    return ConflictError(
        f"Memory {memory_id} kept changing while this write was applied; nothing was changed, try again",
    )


class QdrantMemoryWriteMixin(QdrantMemoryReadMixin):
    """Memory writes: create, update, obsolete and restore"""

    def _ensure_fits(self, memory: MemoryCreate) -> None:
        """Refuse a memory that has more tokens than the models read, so that every word of what is
        stored can be found.

        The embedder reads ``build_embedding_text`` and the reranker reads ``build_memory_text``
        beside the query. Each view is counted with the tokenizer of the model that reads it and
        against what that model leaves: the embedder's tokenizer counts both texts against
        ``memory_token_limit(MEMORY_QUERY_RESERVED_TOKENS)``, and the local reranker's own tokenizer
        counts the second against the same reserve and the special tokens its own pair has (three for
        a BERT model, four for XLM-RoBERTa, whose SentencePiece tokenizer also counts more tokens for
        the same text). A model whose tokenizer the server does not hold (a remote provider) has no
        count, so only the character limits of the request models apply to its view. The view that
        goes furthest over its limit is the one reported.

        Raises:
            MemoryTooLongError: If a view has more tokens than its limit; nothing is embedded or
                stored
        """
        views: list[tuple[int, int]] = []  # (tokens, limit) of each view
        reserve = settings.MEMORY_QUERY_RESERVED_TOKENS
        if self.token_counter is not None:
            limit = memory_token_limit(reserve)
            counts = self.token_counter.count_tokens([build_embedding_text(memory), build_memory_text(memory)])
            views.extend((tokens, limit) for tokens in counts)
        if self.pair_window is not None:
            [tokens] = self.pair_window.count_tokens([build_memory_text(memory)])
            views.append((tokens, memory_token_limit(reserve, self.pair_window.pair_special_tokens)))
        if not views:
            return
        tokens, limit = max(views, key=lambda view: view[0] - view[1])
        if tokens > limit:
            self.metrics.memory_refused()
            raise MemoryTooLongError(tokens, limit)

    async def create_memory(self, user_id: UUID, memory: MemoryCreate) -> Memory:
        """Create a new memory

        The id is a time-ordered UUID generated here. The point is created with ``insert_only``, so a
        repeated request (after a timeout) cannot overwrite what the first one stored. The point goes into the live
        generation by name, after the check that it holds vectors of this server's embedder; when the alias moves
        during the write, the point is written into the new live generation too.

        With a ``key`` the memory is then settled: it becomes the live version of its key
        (``_settle_key``).

        Raises:
            MemoryTooLongError: If the memory has more tokens than the models read (see
                ``_ensure_fits``); nothing is stored
            EmbedderChangedError: If ``aximem re-embed`` switched the memories to another embedder while the server ran.
                Raised before the write, nothing was stored; raised after it (the switch came during the write), the
                memory is in the previous generation and may or may not have been carried over, which the text says
            ConflictError: If the memory was stored but the earlier versions of its key could not
                all be retired
        """
        scope = Scope.of(user_id)
        self._ensure_fits(memory)
        vector = await self._generate_embeddings(build_embedding_text(memory_data=memory))
        point = NewPoint(
            id=uuid.uuid7(),
            vector=vector,
            payload=memory_payload(user_id, memory, token=new_token(), now=datetime.now(UTC)),
        )
        generation = await self.schema.writable_generation()
        while True:
            await self.store.insert(scope, generation, [point])
            live = await self.schema.writable_generation(written=Written.MEMORY)
            if live == generation:
                break
            # The alias moved while the point was written, so it went to a generation that is no longer live (and a copy
            # of the memories may have passed it by). Write it again into the live one; insert-only leaves a copy as it is
            generation = live
        created = memory_from_point(Point(point.id, point.payload))
        if memory.key is None:
            return created
        return await self._settle_key(user_id, created, memory.key)

    async def _settle_key(self, user_id: UUID, saved: Memory, key: str) -> Memory:
        """Leave one live memory of ``key`` among the ones this tenant saved under it: the one with
        the greatest id.

        Qdrant has no unique constraint, so the rule is kept after the insert, by every save: read
        all the live memories of the key and its project (a complete scan, waiting for the replicas
        to agree), put them in id order (the ids are time-ordered UUIDv7) and mark each one but the
        last obsolete, superseded by the next one. The memory that was just saved is in the list, so
        a save that a concurrent save with a greater id overtook retires itself. A memory that
        another save marked first is skipped; the marks are conditional writes (``mark_obsolete``),
        so two saves that mark the same memory leave it marked once. Whatever order two saves finish
        in, the later settle sees both memories and retires the smaller, so when all saves have
        settled one memory of the key is live and none is lost.

        Returns:
            The saved memory as it is stored now: obsolete, with ``superseded_by``, when a later
            save overtook it

        Raises:
            ConflictError: If a mark could not be applied or the replicas never agreed. The memory
                is stored; more than one version stays live until the next save under the key
                settles it
        """
        scope = Scope.of(user_id)
        live = key_scope(key, saved.project).also(equals("is_obsolete", False))
        self.metrics.keyed_save()
        try:
            ids = sorted([point.id async for point in self.store.iterate(scope, self.memories, live, with_payload=False, quorum=True)])
            for older, newer in itertools.pairwise(ids):
                with contextlib.suppress(InvalidStateTransitionError):
                    await self.mark_obsolete(user_id, older, KEY_OBSOLETE_REASON, superseded_by=newer)
                    self.metrics.superseded_version()  # not reached for a version that another save retired first
        except ConflictError as exc:
            raise ConflictError(
                f"Memory {saved.id} was saved under the key {key!r}, but the older versions of the key could not all be "
                f"marked obsolete, so more than one is live for now: {exc} The next save under the key retires them.",
            ) from exc
        return await self.get_memory_by_id(user_id, saved.id)

    async def update_memory(self, user_id: UUID, memory_id: UUID, updated_memory: MemoryUpdate) -> Memory:
        """Apply the changes to a memory as one conditional write of the whole point.

        The embedding is generated before the write, with no lock held. A write that loses to another
        writer is repeated from the new state, and a text that was embedded already is not embedded twice.
        After MAX_CAS_ATTEMPTS lost races the update fails with ConflictError and changes nothing.

        An edit that changes the text the models read (title, content, context, keywords or tags) is
        refused when the result has more tokens than they read (``MemoryTooLongError``); an edit of
        anything else (importance, project) is not, so a memory stored before the limit existed can
        still be edited.

        Raises:
            NotFoundError: If the memory does not exist for this tenant
            MemoryTooLongError: If the edited text has more tokens than the models read; nothing is
                changed
            ConflictError: If concurrent changes kept the write from being applied
            OutcomeUnknownError: If so many writes landed after this one that it cannot be told whether it applied
            EmbedderChangedError: If ``aximem re-embed`` switched the memories to another embedder while the server ran
                (an edit that had landed in the previous generation says that it may or may not have been carried over)
        """
        scope = Scope.of(user_id)
        changes = updated_memory.model_dump(exclude_unset=True)
        embedded: dict[str, list[float]] = {}
        for attempt in range(1, MAX_CAS_ATTEMPTS + 1):
            memory = await self._try_update(scope, memory_id, changes, embedded)
            if memory is not None:
                return memory
            logger.info("memory changed while it was being updated, trying again", extra={
                "memory_id": str(memory_id),
                "user_id": str(user_id),
                "attempt": attempt,
            })
        raise _conflict(memory_id)

    async def _try_update(
        self, scope: Scope, memory_id: UUID, changes: dict[str, Any], embedded: dict[str, list[float]],
    ) -> Memory | None:
        """One attempt: read the memory, write the change conditional on its version, confirm that it applied.

        An attempt works on one generation of the memory collection from start to end, because it writes back the
        vector it read unless the text changed, and a vector read from one generation must not be written into
        another (a re-embedding moves the live alias to a generation with vectors of a different model). When the
        alias moved during the attempt, the write went to a generation that is no longer live and is not confirmed:
        the next attempt makes the change again on the live one, unless that one holds the vectors of another embedder,
        which ends the edit with an ``EmbedderChangedError`` that says the outcome is open. None means the attempt did not apply.
        """
        generation = await self.schema.writable_generation()
        current = await self._current(scope, memory_id, generation=generation, with_vectors=True)
        version = int(current.payload[VERSION_KEY])
        token = new_token()
        payload = edited_payload(current.payload, changes, token=token, now=datetime.now(UTC))
        before = build_embedding_text(memory_data=memory_from_point(current))
        after = build_embedding_text(memory_data=memory_from_point(Point(memory_id, payload)))
        vector = cast(list[float], current.vector)  # read with_vectors=True
        if after != before:
            if after not in embedded:
                self._ensure_fits(memory_from_point(Point(memory_id, payload)))
                embedded[after] = await self._generate_embeddings(after)
            vector = embedded[after]

        await self.store.replace(scope, generation, NewPoint(memory_id, vector, payload), expected_version=version)
        if not await self.store.landed(scope, generation, memory_id, from_version=version, token=token):
            return None
        if await self.schema.writable_generation(written=Written.MEMORY) != generation:
            return None
        return (await self._memories(scope, [Point(memory_id, payload)]))[0]

    async def mark_obsolete(
        self,
        user_id: UUID,
        memory_id: UUID,
        reason: str,
        superseded_by: UUID | None = None,
    ) -> bool:
        """Mark a memory as obsolete (soft delete)

        Raises:
            NotFoundError: If memory not found or doesn't belong to the tenant
            AssociationNotFoundError: If superseded_by memory not found or doesn't belong to the tenant
            InvalidStateTransitionError: If the memory is already obsolete
            ConflictError: If concurrent changes kept the write from being applied
        """
        scope = Scope.of(user_id)
        if superseded_by is not None and not await self.store.get_agreed(
            scope, self.memories, [superseded_by], with_payload=False,
        ):
            raise AssociationNotFoundError(f"Superseding memory {superseded_by} not found")

        def obsolete(now: datetime) -> dict[str, Any]:
            return {
                "is_obsolete": True,
                "obsolete_reason": reason,
                "superseded_by": str(superseded_by) if superseded_by else None,
                "obsoleted_at": stamp(now),
            }

        return await self._toggle(scope, memory_id, was_obsolete=False, changes=obsolete)

    async def restore_obsolete(self, user_id: UUID, memory_id: UUID) -> bool:
        """Clear obsolescence and return the memory to active search.

        Returns True only when the memory was obsolete and now is not; a missing or active memory is False.
        """
        def restore(_now: datetime) -> dict[str, Any]:
            return {"is_obsolete": False, "obsolete_reason": None, "superseded_by": None, "obsoleted_at": None}

        try:
            return await self._toggle(Scope.of(user_id), memory_id, was_obsolete=True, changes=restore)
        except (NotFoundError, InvalidStateTransitionError):
            return False

    async def _toggle(self, scope: Scope, memory_id: UUID, was_obsolete: bool, changes: Any) -> bool:
        """Flip the obsolete state with a write that applies only while the version and the state are the ones read."""
        for _ in range(MAX_CAS_ATTEMPTS):
            current = await self._current(scope, memory_id)
            if bool(current.payload["is_obsolete"]) != was_obsolete:
                state = "already obsolete" if not was_obsolete else "not obsolete"
                raise InvalidStateTransitionError(f"Memory {memory_id} is {state}")
            now = datetime.now(UTC)
            version = int(current.payload[VERSION_KEY])
            token = new_token()
            await self.store.patch(
                scope,
                self.memories,
                memory_id,
                {**changes(now), "updated_at": stamp(now), VERSION_KEY: version + 1, **claim_fields(current.payload, token)},
                expected=Where().also(equals(VERSION_KEY, version), equals("is_obsolete", was_obsolete)),
            )
            if await self.store.landed(scope, self.memories, memory_id, from_version=version, token=token):
                return True
        raise _conflict(memory_id)

    async def _current(
        self, scope: Scope, memory_id: UUID, *, generation: str | None = None, with_vectors: bool = False,
    ) -> Point:
        """The memory as a majority of the replicas hold it (a write is decided on this), in ``generation`` or the live one."""
        points = await self.store.get_agreed(scope, generation or self.memories, [memory_id], with_vectors=with_vectors)
        if not points:
            raise NotFoundError(f"Memory {memory_id} not found")
        return points[0]
