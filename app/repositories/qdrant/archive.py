# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Portable export and import of every memory and link as JSON lines, without vectors.

The file is the second line of defence next to the collection snapshots: it survives a change of embedding
model, of Qdrant version and of cluster shape, because the import embeds every memory again with the
configured provider. It holds every tenant's data, so it is written readable by its owner only.

Layout: one header line, then one line per memory (``kind: memory``) and per link (``kind: link``).
"""
import json
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from app.exceptions import OperatorCommandError
from app.models.memory_models import Memory
from app.protocols.embedding_protocol import EmbeddingsAdapter
from app.protocols.maintenance_protocol import ArchiveSummary
from app.protocols.memory_protocol import StoredMemory
from app.repositories.qdrant.payloads import (
    link_id,
    link_payload,
    memory_from_point,
    new_token,
    payload_of,
    stamp,
)
from app.repositories.qdrant.schema import (
    LINK_VECTOR,
    CollectionNames,
    QdrantSchema,
    Written,
)
from app.repositories.qdrant.store import (
    SYSTEM,
    TENANT_KEY,
    VERSION_KEY,
    NewPoint,
    QdrantStore,
    Scope,
)
from app.utils.embedding_helpers import build_embedding_text
from app.utils.private_files import open_new_private_text_file

logger = logging.getLogger(__name__)

FORMAT = "aximem-export"
# The format name of the release candidates (Axmem 0.6.0rc1 and rc2), same version: an import reads their files, an export
# never writes it. Backups must stay readable across the rename of the product
LEGACY_FORMAT = "axmem-export"
FORMAT_VERSION = 1
IMPORT_BATCH = 64

# What ``json.dumps`` is told to keep non-ASCII text as it is. Handed over as ``**`` on purpose: written out as
# ``ensure_ascii=False``, the mutation run would also try ``ensure_ascii=None``, which json reads as ``False``
_TEXT_AS_IS: dict[str, Any] = {"ensure_ascii": False}


def _uuid(value: Any) -> UUID:
    """The id a record holds as text; ``UUID`` itself would take an integer or raise ``AttributeError`` for it."""
    if not isinstance(value, str):
        raise TypeError("an id must be text")
    return UUID(value)


def _written_by(summary: ArchiveSummary) -> Written | None:
    """What a refusal to write must own up to: the memories the import has stored so far, if any."""
    return Written.IMPORT if summary.memories else None


def _line(record: dict[str, Any]) -> str:
    return json.dumps(record, **_TEXT_AS_IS, separators=(",", ":")) + "\n"


class QdrantArchiveAdapter:
    """Export and import of the memory and link collections."""

    def __init__(self, store: QdrantStore, schema: QdrantSchema, embedder: Callable[[], EmbeddingsAdapter]):
        """``embedder`` builds the embeddings adapter on first use: an export never needs one."""
        self.store = store
        self.schema = schema
        self._embedder = embedder

    # ---- export -----------------------------------------------------------------------------------

    async def export_memories(self, path: Path) -> ArchiveSummary:
        """Write every memory and link to ``path``.

        The file is built next to its target and renamed when complete, so a failed export leaves no half
        file. The scans are complete (``QdrantStore.iterate`` with ``quorum``): a memory that is being rewritten while
        the export reads it is waited for and written in a version the replicas held then, and if the replicas
        never agree about one the export fails instead of leaving it out. Memories and links that other writers
        create or remove while the export runs may or may not be included, so the collections are counted before and
        after: an export with fewer memories than existed when it started is refused (memories are never deleted, so
        it would have lost one), and one whose counts differ from the collections' at the end says so in the
        summary (``memories_at_end``, ``links_at_end``; counted before the file is put in place, so that a count which
        fails ends the export with no file). Stop the writers for an exact copy.

        Raises:
            OperatorCommandError: If the file would hold fewer memories than the collection held when the export began
        """
        live = await self.schema.live_generation()  # a clear error, not a raw 404, when the collections do not exist
        held_at_start = await self.store.count(SYSTEM, live)
        summary = ArchiveSummary()
        tenants: set[str] = set()
        partial = path.with_name(path.name + ".partial")
        # Created anew and written through its descriptor: a link planted at the ``.partial`` name must not redirect it
        out = open_new_private_text_file(partial)
        try:
            with out:
                out.write(_line({
                    "kind": "header", "format": FORMAT, "version": FORMAT_VERSION, "created": stamp(datetime.now(UTC)),
                }))
                async for point in self.store.iterate(SYSTEM, live, quorum=True):
                    stored = memory_from_point(point)
                    out.write(_line({
                        "kind": "memory",
                        "tenant_id": point.payload[TENANT_KEY],
                        "version": int(point.payload[VERSION_KEY]),
                        "memory": stored.model_dump(mode="json", exclude={"linked_memory_ids"}),
                    }))
                    tenants.add(point.payload[TENANT_KEY])
                    summary.memories += 1
                async for link in self.store.iterate(SYSTEM, self.names.links, quorum=True):
                    out.write(_line({
                        "kind": "link",
                        "tenant_id": link.payload[TENANT_KEY],
                        "a": link.payload["a"],
                        "b": link.payload["b"],
                    }))
                    summary.links += 1
            if summary.memories < held_at_start:
                raise OperatorCommandError(  # noqa: TRY301 - caught below to drop the partial file
                    f"The export would hold {summary.memories} memories but {live} held {held_at_start} when it began, "
                    "so it would be missing some. Nothing was written; run the export again, with the writers stopped",
                )
            # Counted before the file is put in place: a failed count ends the export with no file, like any other failure,
            # and not with an error about a file that is there
            summary.memories_at_end = await self.store.count(SYSTEM, live)
            summary.links_at_end = await self.store.count(SYSTEM, self.names.links)
            partial.replace(path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        summary.tenants = len(tenants)
        logger.info("Exported memories", extra={"memories": summary.memories, "links": summary.links, "export_path": str(path)})
        return summary

    @property
    def names(self) -> CollectionNames:
        return self.schema.names

    # ---- import -----------------------------------------------------------------------------------

    async def import_memories(self, path: Path) -> ArchiveSummary:
        """Read an export and store what is not stored yet, embedding each memory with the configured provider.

        A memory or link that already exists (same id) is left exactly as it is, so an import can be
        repeated. A line that cannot be read is skipped and counted.

        Raises:
            ValueError: If the file is not an export of this format
            EmbedderChangedError: If ``aximem-admin re-embed`` switched the memories to another embedder while the server ran.
                Raised before the first batch is written, nothing was stored; raised after a batch was written (the
                first included), the batches written so far are in the previous generation and may or may not have been
                carried over, which the text says, and the import is to be repeated after the restart (what exists is
                left as it is)
        """
        summary = ArchiveSummary()
        tenants: set[str] = set()
        memories: list[StoredMemory] = []
        links: list[tuple[UUID, UUID, UUID]] = []
        # Read as bytes and decoded line by line: a line that is not UTF-8 is a line to skip, not the end of the import
        with path.open("rb") as source:
            self._read_header(source.readline())
            for number, raw in enumerate(source, start=2):
                record = self._parse(raw, number, summary)
                if record is None:
                    continue
                if record["kind"] == "memory":
                    stored = self._stored(record, number, summary)
                    if stored is not None:
                        memories.append(stored)
                        tenants.add(str(stored.tenant_id))
                elif record["kind"] == "link":
                    link = self._link(record, number, summary)
                    if link is not None:
                        links.append(link)
                else:
                    self._skip(number, summary, "unknown record kind")
                if len(memories) >= IMPORT_BATCH:
                    summary.memories += await self._store_memories(memories, written=_written_by(summary))
                    memories.clear()
        summary.memories += await self._store_memories(memories, written=_written_by(summary))
        summary.links = await self._store_links(links, summary)  # nothing counted a link before this
        summary.tenants = len(tenants)
        logger.info("Imported memories", extra={"memories": summary.memories, "links": summary.links, "skipped": summary.skipped})
        return summary

    @staticmethod
    def _read_header(line: bytes) -> None:
        try:
            header = json.loads(line.decode())
        except (ValueError, RecursionError) as exc:  # not UTF-8, not JSON, nested too deep, or a number of thousands of digits
            raise ValueError("The file is not an Aximem export: its first line is not JSON") from exc
        if not isinstance(header, dict) or header.get("format") not in (FORMAT, LEGACY_FORMAT):
            raise ValueError("The file is not an Aximem export: the header names another format")
        if header.get("version") != FORMAT_VERSION:
            raise ValueError(f"Export format version {header.get('version')} is not supported (expected {FORMAT_VERSION})")

    @staticmethod
    def _skip(number: int, summary: ArchiveSummary, reason: str) -> None:
        summary.skipped += 1
        logger.warning("Skipped a line of the import", extra={"line": number, "reason": reason})

    def _parse(self, raw: bytes, number: int, summary: ArchiveSummary) -> dict[str, Any] | None:
        if not raw.strip():
            return None
        try:
            record = json.loads(raw.decode())
        except (ValueError, RecursionError):  # not UTF-8, not JSON, nested too deep, or a number of thousands of digits
            self._skip(number, summary, "not JSON")
            return None
        if not isinstance(record, dict) or "kind" not in record:
            self._skip(number, summary, "not a record")
            return None
        return record

    def _stored(self, record: dict[str, Any], number: int, summary: ArchiveSummary) -> StoredMemory | None:
        try:
            memory = Memory.model_validate(record["memory"])
            stored = StoredMemory(memory=memory, tenant_id=_uuid(record["tenant_id"]), version=max(int(record["version"]), 1))
            if not build_embedding_text(memory).strip():
                raise ValueError  # noqa: TRY301 - no message; the handler below drops it
            json.dumps(memory.model_dump(mode="json"), **_TEXT_AS_IS).encode()  # a lone surrogate cannot be sent on
        except (KeyError, ValueError, TypeError, OverflowError, ValidationError):
            self._skip(number, summary, "invalid memory")
            return None
        return stored

    def _link(self, record: dict[str, Any], number: int, summary: ArchiveSummary) -> tuple[UUID, UUID, UUID] | None:
        try:
            return _uuid(record["tenant_id"]), _uuid(record["a"]), _uuid(record["b"])
        except (KeyError, ValueError, TypeError):
            self._skip(number, summary, "invalid link")
            return None

    async def _store_memories(self, batch: list[StoredMemory], *, written: Written | None = None) -> int:
        """Embed and create the memories of ``batch`` that the live collection does not hold; return how many were created.

        ``written`` says what the import stored before this batch, for the refusal when the embedder changed meanwhile.
        """
        if not batch:
            return 0
        generation = await self.schema.writable_generation(written=written)
        present = {
            point.id for point in await self.store.get_agreed(
                SYSTEM, generation, [s.memory.id for s in batch], with_payload=False,
            )
        }
        fresh = [stored for stored in batch if stored.memory.id not in present]
        if not fresh:
            return 0
        vectors = await self._embedder().generate_embeddings([build_embedding_text(s.memory) for s in fresh])
        token = new_token()
        points = [NewPoint(s.memory.id, vector, payload_of(s, token=token)) for s, vector in zip(fresh, vectors, strict=True)]
        await self._insert_batch(points, written=written)
        return len(points)

    async def _insert_batch(self, points: list[NewPoint], *, written: Written | None) -> None:
        """Write ``points`` into the live generation and look at it again afterwards, like a create.

        A switch to another embedder ends the import with the refusal that says the batch was written; one to a
        generation of the same embedder has the batch written into it too (insert-only leaves a copy that a re-embed
        made as it is).
        """
        target = await self.schema.writable_generation(written=written)
        while True:
            await self.store.insert(SYSTEM, target, points)
            live = await self.schema.writable_generation(written=Written.IMPORT)
            if live == target:  # pragma: no mutate - ``!=`` writes the same batch for ever, which no test can end
                return
            # The alias moved while the batch was written, so it went to a generation that is no longer live (and a copy
            # of the memories may have passed it by). Write it again into the live one; insert-only leaves a copy as it is
            target = live

    async def _store_links(self, links: Iterable[tuple[UUID, UUID, UUID]], summary: ArchiveSummary) -> int:
        """Create the links whose two memories exist for their tenant; the others are skipped."""
        created = 0
        now = datetime.now(UTC)
        for tenant, first, second in links:
            scope = Scope.of(tenant)
            ends = await self.store.get_agreed(scope, self.names.live, [first, second], with_payload=False)
            if len(ends) != len({first, second}) or first == second:
                summary.skipped += 1
                continue
            payload = link_payload(tenant, first, second, token=new_token(), now=now)
            point = NewPoint(link_id(tenant, first, second), LINK_VECTOR, payload)
            existing = await self.store.get_agreed(scope, self.names.links, [point.id], with_payload=False)
            await self.store.insert(scope, self.names.links, [point])
            created += 0 if existing else 1
        return created
