# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A hybrid search on a real three-node cluster: the keyword leg finds an exact identifier, whichever node answers.

The collections have three shards and three replicas, so the statistics of a keyword leg are per shard and the fusion merges the
shards; only the ranks decide. Each node is asked on its own (``NodePool.only``) and must return the same note.
"""
from uuid import uuid4

import pytest

from app.models.memory_models import MemoryCreate
from app.repositories.qdrant.store import QdrantStore, Scope, Where, equals
from tests.cluster.cluster_support import wait_until_the_nodes_agree

pytestmark = pytest.mark.cluster

LONG_NOTE = (
    "The nightly build pipeline compiles the importer, runs the unit tests, packs the container image and uploads the "
    "artifacts to the registry. When the registry is slow the upload step is retried three times with a growing delay. "
) * 3


async def test_every_node_finds_a_note_by_an_identifier_that_vector_search_misses(cluster, cluster_stack, repo):
    tenant = uuid4()
    for number in range(1, 41):
        await repo.create_memory(tenant, MemoryCreate(
            title=f"Issue #{number} triage", content=f"Triaged issue #{number}: labelled, assigned and scheduled for the next sprint.",
            context="Cluster test", keywords=["triage"], tags=["issue"], importance=5,
        ))
    needle = await repo.create_memory(tenant, MemoryCreate(
        title="Nightly build pipeline", content=LONG_NOTE + "Related: see #2335 for the retry bug.", context="Build notes",
        keywords=["build"], tags=["ci"], importance=5,
    ))
    report = await wait_until_the_nodes_agree(cluster_stack)
    assert report.consistent, report
    vector = await repo.embedding_adapter.generate_embedding("#2335")

    for index in range(len(cluster.urls)):
        node = QdrantStore(cluster_stack.pool.only(index))
        where = Where().also(equals("is_obsolete", False))
        dense = await node.search(Scope.of(tenant), repo.memories, query=vector, where=where, limit=20)
        hybrid = await node.search_hybrid(
            Scope.of(tenant), repo.memories, vector=vector, text="#2335", fields=["content"], dense_weight=2.0, where=where,
            limit=5, leg_limit=20,
        )

        assert needle.id not in [point.id for point in dense], f"node {index}: the vector search found it, the premise fails"
        assert needle.id in [point.id for point in hybrid], f"node {index}: the hybrid search did not find it"
