# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Layout of the Qdrant collections: names, vector configuration, payload indexes and generations.

The live memory collection is an alias, ``<prefix>_memories``, onto one *generation*, a collection named
``<prefix>_memories_<timestamp>``. Re-embedding fills a new generation and then moves the alias, so the
live name never changes. The links live in a collection of their own, ``<prefix>_links``.
"""
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config.settings import EMBEDDING_PROVIDERS, canonical_choice, settings
from app.exceptions import EmbedderChangedError, QdrantStartupError
from app.repositories.qdrant.client import NodePool, describe_request_failure
from app.repositories.qdrant.embedder_profile import (
    PREFIX_KEYS,
    PROFILE_KEYS,
    REVISION,
    claimed_record,
    profile_record,
    same_revision,
)

logger = logging.getLogger(__name__)

# The HTTP status that Qdrant answers when the collection a request creates exists already
_CONFLICT_STATUS = 409

# Payload fields of a memory point that filters, orderings or conditional writes read. Qdrant scans an
# unindexed field, and a condition on a value of the wrong type silently matches nothing, so every field a
# filter names has an index and is always written with its exact type.
TENANT_INDEX = qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, is_tenant=True)
IndexSpec = qm.KeywordIndexParams | qm.TextIndexParams | qm.PayloadSchemaType
MEMORY_INDEXES: dict[str, IndexSpec] = {
    "tenant_id": TENANT_INDEX,
    "project": qm.PayloadSchemaType.KEYWORD,
    "key": qm.PayloadSchemaType.KEYWORD,
    "tags": qm.PayloadSchemaType.KEYWORD,
    "is_obsolete": qm.PayloadSchemaType.BOOL,
    "version": qm.PayloadSchemaType.INTEGER,
    "importance": qm.PayloadSchemaType.INTEGER,
    "created_at": qm.PayloadSchemaType.DATETIME,
    "updated_at": qm.PayloadSchemaType.DATETIME,
}
LINK_INDEXES: dict[str, IndexSpec] = {
    "tenant_id": TENANT_INDEX,
    "a": qm.PayloadSchemaType.KEYWORD,
    "b": qm.PayloadSchemaType.KEYWORD,
}


def lexical_index() -> qm.TextIndexParams:
    """The full-text index of a field the keyword leg searches: the ``word`` tokenizer and BM25
    scoring.

    ``word`` splits on anything that is not a letter or a digit, so ``#2335`` is found by ``2335``,
    ``db2`` stays one term and ``ADR-0042`` is ``adr`` and ``0042``. The ``multilingual`` tokenizer
    is not used: it drops numbers. Stemming and stop words stay off, since the text is technical and
    holds identifiers. BM25 scoring (Qdrant 1.20.0) ranks by term frequency and length with the
    statistics of the data; a 1.19 server accepts the parameter and drops it, which ``_verify``
    catches.
    """
    return qm.TextIndexParams(
        type=qm.TextIndexType.TEXT,
        tokenizer=qm.TokenizerType.WORD,
        scoring=qm.TextScoringParams(type=qm.TextScoringType.BM25),
    )


def memory_indexes() -> dict[str, IndexSpec]:
    """The payload indexes of a memory collection: those the filters need, and a full-text index
    for each field of the keyword leg."""
    if not settings.LEXICAL_SEARCH_ENABLED:
        return dict(MEMORY_INDEXES)
    return {**MEMORY_INDEXES, **{field: lexical_index() for field in settings.LEXICAL_SEARCH_FIELDS}}


# The metadata key under which a memory generation records what produced its vectors
EMBEDDER_KEY = "aximem_embedder"
# The key of the release candidates (Axmem 0.6.0rc1 and rc2): read when EMBEDDER_KEY is missing, so that a collection they
# made keeps its record, and never written
LEGACY_EMBEDDER_KEY = "axmem_embedder"

# Link points carry no vector worth searching; Qdrant still wants one per point, so each holds a single
# number and the collection builds no HNSW graph for them.
LINK_VECTOR = [0.0]


def embedder_identity(dimensions: int) -> dict[str, Any]:
    """What produced (or will produce) the vectors of a memory generation, as the settings describe it now.

    These are the settings whose change makes stored vectors incomparable with new ones, the ones
    the migration guide lists: the provider, the model, the width, the precision of the local
    engine, the backend behind a gateway and the profile of the embedder
    (``embedder_profile.profile_record``: the revision of the model, its pooling and the prefixes
    written before a stored text and before a query).
    """
    provider = canonical_choice("EMBEDDING_PROVIDER", settings.EMBEDDING_PROVIDER, EMBEDDING_PROVIDERS)
    identity: dict[str, Any] = {"provider": provider, "model": settings.EMBEDDING_MODEL, "dimensions": dimensions}
    if provider == "TensorRT":
        identity["precision"] = "tf32" if settings.EMBEDDING_TF32 else "fp32"
    if provider == "gateway":
        identity["gateway"] = f"{settings.GATEWAY_BACKEND}/{settings.GATEWAY_MODEL}"
    identity.update(profile_record(provider))
    return identity


# The order in which a refusal names what produced the vectors: the order ``embedder_identity`` writes it in. A server hands the
# record back in an order of its own (a single node keeps the order of the keys, a cluster does not), so the message is built
# in this order and not in the one that comes back; a key that is not named here follows, sorted
IDENTITY_ORDER = ("provider", "model", "dimensions", "precision", "gateway", *PROFILE_KEYS)
_ABSENT = object()


def _in_order(keys: Iterable[Any]) -> list[Any]:
    def place(key: Any) -> tuple[int, str]:
        known = key in IDENTITY_ORDER
        return (IDENTITY_ORDER.index(key) if known else len(IDENTITY_ORDER), str(key))

    return sorted(keys, key=place)


def _describe_identity(identity: Any) -> str:
    if not isinstance(identity, dict):
        return "an unreadable record"
    return ", ".join(
        f"{key} {identity[key]!r}" if key in PREFIX_KEYS else f"{key} {identity[key]}"
        for key in _in_order(identity)
    )


def _shown(value: Any) -> str:
    return "not set" if value is _ABSENT else repr(value)


def _identity_differences(claimed: Any, wanted: dict[str, Any]) -> list[str]:
    """How the record of a generation (``claimed_record``) differs from the embedder the settings
    describe, one phrase for each key in the order of ``IDENTITY_ORDER``; empty when the vectors are
    comparable.

    A revision counts only when both sides name one. Any other key that one side has and the other
    lacks, or has with another value, is a difference.
    """
    if not isinstance(claimed, dict):
        return ["the record of the embedder cannot be read"]
    return [
        f"{key} is {_shown(claimed.get(key, _ABSENT))} in the collection "
        f"but {_shown(wanted.get(key, _ABSENT))} in the settings"
        for key in _in_order(claimed.keys() | wanted.keys())
        if claimed.get(key, _ABSENT) != wanted.get(key, _ABSENT)
        and not (key == REVISION and same_revision(claimed.get(key), wanted.get(key)))
    ]


class Written(StrEnum):
    """What a caller had written into the generation that was live before the alias moved to another embedder's."""

    MEMORY = "memory"
    IMPORT = "import"


# The settings a refusal names as the ones that describe the embedder
EMBEDDER_SETTINGS = (
    "EMBEDDING_PROVIDER, EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, EMBEDDING_TF32, GATEWAY_BACKEND, "
    "GATEWAY_MODEL, EMBEDDING_POOLING, EMBEDDING_QUERY_PREFIX, EMBEDDING_DOCUMENT_PREFIX"
)

# What the refusal says of a write that was made: "nothing was written" would be untrue, and the advice differs. A
# memory has no key the caller could repeat safely; an import leaves a memory that exists (same id) as it is
_OPEN_OUTCOME = {
    Written.MEMORY: (
        "The write was made just before the switch, into the previous collection, and `aximem-admin re-embed` may or may "
        "not have carried it into the new one: look for the memory before repeating the request."
    ),
    Written.IMPORT: (
        "The import was written, wholly or in part, just before the switch, into the previous collection, and `aximem "
        "re-embed` may or may not have carried it into the new one: repeat the import after the restart, which leaves a "
        "memory that exists as it is, so nothing is stored twice."
    ),
}


@dataclass(frozen=True)
class CollectionNames:
    """The names this deployment uses, derived from ``QDRANT_COLLECTION_PREFIX``."""

    prefix: str

    @property
    def live(self) -> str:
        """The alias that serves memories now."""
        return f"{self.prefix}_memories"

    @property
    def links(self) -> str:
        return f"{self.prefix}_links"

    @property
    def links_staging(self) -> str:
        """Where the links wait while ``re-embed`` moves them into a collection of another layout."""
        return f"{self.links}_relayout"

    def new_generation(self) -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%dt%H%M%S")
        return f"{self.live}_{stamp}{uuid.uuid4().hex[:4]}"


def _layout_problems(params: qm.CollectionParams) -> list[str]:
    """How the shard count, the replication factor and the write consistency factor of a collection differ from the settings."""
    return [
        f"{label} is {found} but QDRANT_{label.upper()} is {wanted}"
        for label, found, wanted in (
            ("shard_number", params.shard_number, settings.QDRANT_SHARD_NUMBER),
            ("replication_factor", params.replication_factor, settings.QDRANT_REPLICATION_FACTOR),
            ("write_consistency_factor", params.write_consistency_factor, settings.QDRANT_WRITE_CONSISTENCY_FACTOR),
        )
        if found != wanted
    ]


def _index_type(schema: qm.PayloadIndexInfo) -> str:
    return str(schema.data_type.value)


def _expected_index_type(spec: IndexSpec) -> str:
    if isinstance(spec, qm.KeywordIndexParams):
        return str(qm.PayloadSchemaType.KEYWORD.value)
    if isinstance(spec, qm.TextIndexParams):
        return str(qm.PayloadSchemaType.TEXT.value)
    return str(spec.value)


def _lexical_index_problem(existing: qm.PayloadIndexInfo, spec: qm.TextIndexParams) -> str | None:
    """How a full-text index that exists differs from ``spec`` in what the keyword leg depends on,
    or None.

    A server older than 1.20.0 answers 200 to an index request that names BM25 scoring and silently
    leaves the parameter out, and then refuses the first text query; an index made with another
    tokenizer finds other terms than the leg expects.
    """
    params = existing.params  # None for a text index made with no parameters
    if (
        not isinstance(params, qm.TextIndexParams)
        or not isinstance(params.scoring, qm.TextScoringParams)
        or params.scoring.type != qm.TextScoringType.BM25
    ):
        return "has no BM25 scoring (a server older than 1.20.0 accepts the parameter and drops it)"
    if params.tokenizer != spec.tokenizer:
        found = params.tokenizer.value if params.tokenizer else "default"
        wanted = spec.tokenizer.value if spec.tokenizer else "default"
        return f"uses the {found} tokenizer but {wanted} is required"
    return None


def _require_index_as_specified(collection: str, field: str, existing: qm.PayloadIndexInfo | None, spec: IndexSpec) -> None:
    """Raise ``QdrantStartupError`` when the payload index of ``field`` exists and is not what
    ``spec`` asks for.

    An index that does not exist is not a problem here: ``_ensure_indexes`` makes it.
    """
    if existing is None:
        return
    if _index_type(existing) != _expected_index_type(spec):
        raise QdrantStartupError(
            f"Qdrant collection {collection}: the payload index of {field} is {_index_type(existing)} "
            f"but {_expected_index_type(spec)} is required",
        )
    problem = _lexical_index_problem(existing, spec) if isinstance(spec, qm.TextIndexParams) else None
    if problem is not None:
        raise QdrantStartupError(
            f"Qdrant collection {collection}: the full-text index of {field} {problem}. Drop that payload index "
            "(DELETE /collections/<name>/index/<field>) and restart: it is created again with the "
            "right parameters",
        )


class QdrantSchema:
    """Creates, verifies and switches the collections. These are operator-level calls: no point data passes through."""

    def __init__(self, pool: NodePool, names: CollectionNames | None = None, dimensions: int | None = None):
        self.pool = pool
        self.names = names or CollectionNames(settings.QDRANT_COLLECTION_PREFIX)
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS
        # The generation whose recorded embedder was found to be this process's, so a write asks Qdrant once per generation
        self._confirmed: str | None = None

    # ---- start-up ---------------------------------------------------------------------------------

    async def ensure(self, *, replacing: bool = False) -> None:
        """Make the collections exist and match the settings, or raise ``QdrantStartupError``.

        A collection that already exists is never altered: the shard count and the replication are fixed
        at creation, so a difference from the settings is reported instead of silently kept. The memory collection
        must also hold vectors of the embedder the settings describe (it records which one made them).
        ``replacing=True`` is for the re-embedding, which fills a new collection and moves the live alias to it: it
        accepts a live memory collection whose vectors are of another width or another embedder and whose layout
        (shards, replicas, write consistency) differs from the settings, and a links collection whose layout differs
        (the re-embedding rebuilds it). Everything else is still checked.
        """
        try:
            await self.pool.require_supported_server()
            # Creating a collection goes through the cluster's consensus, which can time out under load (a 500
            # answer); every step checks what exists first, so a repeat continues where the failed one stopped
            attempts = settings.QDRANT_WRITE_ATTEMPTS
            await self.pool.run(lambda client: self._ensure_links(client, replacing), attempts=attempts)
            await self.pool.run(lambda client: self._ensure_live(client, replacing), attempts=attempts)
        except (UnexpectedResponse, ResponseHandlingException) as exc:
            # A node that is down, or a key it refuses, is the most common reason a start fails: say so in a line
            raise QdrantStartupError(describe_request_failure(exc)) from exc

    async def _ensure_links(self, client: AsyncQdrantClient, replacing: bool) -> None:
        name = self.names.links
        if not replacing:
            await self._require_no_unfinished_relayout(client)
        if not await client.collection_exists(name):
            await self._create_links(client, name)
        await self._verify(client, name, vector_size=len(LINK_VECTOR), indexes=LINK_INDEXES, layout=not replacing)

    async def _create_links(self, client: AsyncQdrantClient, name: str) -> None:
        await self._create(
            client,
            name,
            qm.VectorParams(size=len(LINK_VECTOR), distance=qm.Distance.DOT, hnsw_config=qm.HnswConfigDiff(m=0)),
            hnsw=qm.HnswConfigDiff(m=0),
        )

    async def _ensure_live(self, client: AsyncQdrantClient, replacing: bool) -> None:
        alias = self.names.live
        generation = await self._generation_behind(client, alias)
        if generation is None:
            if await client.collection_exists(alias):
                raise QdrantStartupError(
                    f"Qdrant holds a collection named {alias}, which is the name of the live alias; "
                    "choose another QDRANT_COLLECTION_PREFIX or remove that collection",
                )
            generation = await self._create_memory_generation(client)
            await client.update_collection_aliases(
                change_aliases_operations=[
                    qm.CreateAliasOperation(create_alias=qm.CreateAlias(collection_name=generation, alias_name=alias)),
                ],
            )
            logger.info("Created the memory collection", extra={"generation": generation})
        await self._verify(
            client,
            generation,
            vector_size=None if replacing else self.dimensions,
            indexes=memory_indexes(),
            layout=not replacing,
        )
        if not replacing:
            await self._check_embedder(client, generation)

    async def _require_no_unfinished_relayout(self, client: AsyncQdrantClient) -> None:
        """Refuse to go on while the links wait in the staging collection of a ``re-embed`` that did not finish.

        The links collection is removed and made again in the new layout before the staged links are copied back. A run
        that stopped in between leaves a links collection that is missing or empty and passes every other check, so a
        server would start without the links, and a backup or an export would leave them out, without a word.
        """
        staging = self.names.links_staging
        if await client.collection_exists(staging):
            raise QdrantStartupError(
                f"Qdrant collection {staging} holds the links of {self.names.links}: an `aximem-admin re-embed` that moved the "
                f"links into another layout stopped before it copied them back, so {self.names.links} may be missing or "
                "hold only some of them. Run `aximem-admin re-embed` again; it finishes the links first",
            )

    async def require_links_whole(self) -> None:
        """Raise ``QdrantStartupError`` while the links wait in the staging collection of an unfinished ``re-embed``."""
        await self._read(self._require_no_unfinished_relayout)

    async def _check_embedder(self, client: AsyncQdrantClient, generation: str) -> None:
        """Refuse a memory collection whose vectors another embedder made; record the embedder of one that says nothing.

        A switch of provider, model, precision, pooling or prefix that keeps the width passes the
        width check, and queries would then be embedded in another vector space than the stored
        vectors. A collection made before the embedder was recorded is taken to be the configured
        one, and one made before its profile was recorded to hold the vectors of the code of that
        time (CLS pooling, no prefix): either starts while the settings still say that, and is
        refused when they say another (``claimed_record``). The first records the embedder now.
        """
        wanted = embedder_identity(self.dimensions)
        metadata = await self._embedder_metadata(client, generation)
        recorded = self._recorded_in(metadata)
        claimed = claimed_record(recorded, wanted)
        if differences := _identity_differences(claimed, wanted):
            raise QdrantStartupError(
                f"Qdrant collection {generation} holds vectors made with "
                f"{_describe_identity(claimed)}, but the settings describe "
                f"{_describe_identity(wanted)}: re-embed needed "
                f"({'; '.join(differences)}). The settings that describe the embedder are "
                f"{EMBEDDER_SETTINGS}. Run `aximem-admin re-embed` to embed the memories again with the "
                "configured embedder, or change the settings back",
            )
        if recorded is None:
            await client.update_collection(generation, metadata={EMBEDDER_KEY: wanted})
            logger.warning(
                "The memory collection did not record which embedder made its vectors; recorded the configured one",
                extra={"generation": generation},
            )
        elif EMBEDDER_KEY not in metadata:
            await client.update_collection(generation, metadata={EMBEDDER_KEY: wanted})
            logger.info(
                "The memory collection recorded its embedder under the key of the release candidates (axmem_embedder); "
                "recorded it under the current key",
                extra={"generation": generation},
            )

    # ---- generations ------------------------------------------------------------------------------

    async def _read[T](self, call: Callable[[AsyncQdrantClient], Awaitable[T]]) -> T:
        """Run a read on the first node that answers: a cluster with a silent node is still inspectable."""
        return await self.pool.run(call, attempts=len(self.pool.clients))

    async def live_generation(self) -> str:
        """Name of the collection the live alias points at."""
        generation = await self._read(lambda client: self._generation_behind(client, self.names.live))
        if generation is None:
            raise QdrantStartupError(f"The alias {self.names.live} does not exist yet; start the server once to create it")
        return generation

    async def writable_generation(self, *, written: Written | None = None) -> str:
        """Name of the live generation, once it is known to hold vectors of the embedder this process embeds with.

        ``ensure`` checks the embedder when a process starts. A server that keeps running while ``aximem-admin re-embed`` moves
        the alias to a generation of another embedder would otherwise go on writing vectors of the old model into it, and
        the stored vectors of two models cannot be compared. The write paths ask for the generation here, which looks at
        the record of a generation once, the first time it is live for this process, and raises ``EmbedderChangedError``
        when it names another embedder. A generation that records none is taken to be the configured one, as in ``ensure``.

        ``written`` is for the look that follows a write into the generation that was live before (a created or edited
        memory, or the batches of an import written so far, the one just written included): when the alias has moved
        to another embedder's generation
        by then, the write is not nothing. It was made while the previous generation was live, and the copy that
        ``aximem-admin re-embed`` makes after the switch may carry it into the new one, so the refusal says that the outcome is
        open and what to do about it (a caller that repeated a create could store the memory twice).
        """
        generation = await self.live_generation()
        if generation != self._confirmed:
            recorded = await self._read(lambda client: self._recorded_embedder(client, generation))
            wanted = embedder_identity(self.dimensions)
            claimed = claimed_record(recorded, wanted)
            if _identity_differences(claimed, wanted):
                outcome = "Nothing was written." if written is None else _OPEN_OUTCOME[written]
                raise EmbedderChangedError(
                    f"The memory collection {generation} now holds vectors made with "
                    f"{_describe_identity(claimed)}, but this server embeds with "
                    f"{_describe_identity(wanted)}: `aximem-admin re-embed` switched the memories to "
                    f"another embedder while the server was running. {outcome} Restart the "
                    "server with the settings of the new embedder (and stop every server before "
                    "the next `aximem-admin re-embed`)",
                )
            self._confirmed = generation
        return generation

    @staticmethod
    async def _recorded_embedder(client: AsyncQdrantClient, generation: str) -> Any:
        return QdrantSchema._recorded_in(await QdrantSchema._embedder_metadata(client, generation))

    @staticmethod
    async def _embedder_metadata(client: AsyncQdrantClient, generation: str) -> dict[str, Any]:
        return dict((await client.get_collection(generation)).config.metadata or {})

    @staticmethod
    def _recorded_in(metadata: dict[str, Any]) -> Any:
        """The embedder that the metadata of a generation records, or ``None`` when it records none.

        The current key wins when both are there; the key of the release candidates is read when the current one is missing.
        """
        return metadata.get(EMBEDDER_KEY, metadata.get(LEGACY_EMBEDDER_KEY))

    async def live_exists(self) -> bool:
        return await self._read(lambda client: self._generation_behind(client, self.names.live)) is not None

    async def create_generation(self) -> str:
        """Create an empty memory collection with the configured dimensions and settings; return its name."""
        return await self.pool.run(self._create_memory_generation, attempts=settings.QDRANT_WRITE_ATTEMPTS)

    async def activate(self, generation: str) -> None:
        """Point the live alias at ``generation``: one request, so readers see the old or the new generation, never neither.

        Repeating it after an ambiguous failure is safe: the alias is looked at first, so an answer that was lost does
        not make the repeat fail on an alias that already moved. The alias is created when it does not exist yet.
        """
        alias = self.names.live

        async def switch(client: AsyncQdrantClient) -> None:
            behind = await self._generation_behind(client, alias)
            if behind == generation:
                return
            operations: list[qm.AliasOperations] = []
            if behind is not None:
                operations.append(qm.DeleteAliasOperation(delete_alias=qm.DeleteAlias(alias_name=alias)))
            operations.append(
                qm.CreateAliasOperation(create_alias=qm.CreateAlias(collection_name=generation, alias_name=alias)),
            )
            await client.update_collection_aliases(change_aliases_operations=operations)

        await self.pool.run(switch, attempts=settings.QDRANT_WRITE_ATTEMPTS)
        logger.info("Activated memory generation", extra={"generation": generation})

    async def make_live(self, generation: str) -> None:
        """Make ``generation`` the live one whether or not the alias exists yet."""
        await self.activate(generation)

    async def discard(self, collection: str) -> None:
        """Delete a collection; one that does not exist is not an error (Qdrant answers that with ``false``)."""
        await self.pool.run(lambda client: client.delete_collection(collection), attempts=settings.QDRANT_WRITE_ATTEMPTS)

    async def exists(self, collection: str) -> bool:
        return await self._read(lambda client: client.collection_exists(collection))

    async def links_layout_differs(self) -> bool:
        """Whether the links collection exists with a shard count, replication factor or write consistency factor
        other than the settings'."""
        if not await self.exists(self.names.links):
            return False
        info = await self._read(lambda client: client.get_collection(self.names.links))
        return bool(_layout_problems(info.config.params))

    async def create_links_collection(self, name: str) -> None:
        """Create a collection of the links' shape (vector, indexes) in the layout the settings describe, or check the one that exists."""
        async def create(client: AsyncQdrantClient) -> None:
            if not await client.collection_exists(name):
                await self._create_links(client, name)
            await self._verify(client, name, vector_size=len(LINK_VECTOR), indexes=LINK_INDEXES)

        await self.pool.run(create, attempts=settings.QDRANT_WRITE_ATTEMPTS)

    async def vector_width(self, generation: str) -> int | None:
        """How many numbers each vector of a generation has."""
        info = await self._read(lambda client: client.get_collection(generation))
        vectors = info.config.params.vectors
        return vectors.size if isinstance(vectors, qm.VectorParams) else None

    # ---- helpers ----------------------------------------------------------------------------------

    @staticmethod
    async def _generation_behind(client: AsyncQdrantClient, alias: str) -> str | None:
        aliases = await client.get_aliases()
        for description in aliases.aliases:
            if description.alias_name == alias:
                return description.collection_name
        return None

    async def _create_memory_generation(self, client: AsyncQdrantClient) -> str:
        name = self.names.new_generation()
        await self._create(
            client,
            name,
            qm.VectorParams(size=self.dimensions, distance=qm.Distance.COSINE),
            hnsw=None,
            metadata={EMBEDDER_KEY: embedder_identity(self.dimensions)},
        )
        try:
            await self._ensure_indexes(client, name, memory_indexes())
        except BaseException:
            # A generation without its indexes is never used, and every failed start would leave another behind
            with contextlib.suppress(Exception):
                await client.delete_collection(name)
            raise
        return name

    @staticmethod
    async def _create(
        client: AsyncQdrantClient,
        name: str,
        vectors: qm.VectorParams,
        hnsw: qm.HnswConfigDiff | None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        try:
            await client.create_collection(
                name,
                vectors_config=vectors,
                shard_number=settings.QDRANT_SHARD_NUMBER,
                replication_factor=settings.QDRANT_REPLICATION_FACTOR,
                write_consistency_factor=settings.QDRANT_WRITE_CONSISTENCY_FACTOR,
                hnsw_config=hnsw,
                metadata=metadata,
            )
        except UnexpectedResponse as exc:
            # Another process created it between our check and this request: use theirs, verified below
            if exc.status_code != _CONFLICT_STATUS:
                raise

    @staticmethod
    async def _ensure_indexes(
        client: AsyncQdrantClient,
        name: str,
        indexes: dict[str, IndexSpec],
    ) -> None:
        info = await client.get_collection(name)
        for field, spec in indexes.items():
            if field not in info.payload_schema:
                await client.create_payload_index(name, field, field_schema=spec, wait=True)

    async def _verify(
        self,
        client: AsyncQdrantClient,
        name: str,
        vector_size: int | None,
        indexes: dict[str, IndexSpec],
        layout: bool = True,
    ) -> None:
        """Raise ``QdrantStartupError`` when the collection differs from the settings in a way that cannot be changed.

        ``layout=False`` leaves the shard count, the replication factor and the write consistency factor unchecked,
        for a collection that a re-embedding is about to replace.
        """
        info = await client.get_collection(name)
        params = info.config.params
        vectors = params.vectors
        found_size = vectors.size if isinstance(vectors, qm.VectorParams) else None
        problems: list[str] = []
        if vector_size is not None and found_size != vector_size:
            problems.append(
                f"vectors are {found_size} wide but {vector_size} are configured "
                "(EMBEDDING_DIMENSIONS; run `aximem-admin re-embed` after changing the model)",
            )
        if layout:
            problems.extend(_layout_problems(params))
        if problems:
            raise QdrantStartupError(
                f"Qdrant collection {name} does not match the settings: " + "; ".join(problems)
                + ". These are fixed when a collection is created: change the settings back, or run `aximem-admin re-embed`, "
                "which moves the memories to a collection of the layout the settings describe and rebuilds the links "
                "collection in it.",
            )
        for field, spec in indexes.items():
            _require_index_as_specified(name, field, info.payload_schema.get(field), spec)
        await self._ensure_indexes(client, name, indexes)
