# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A refusal names what produced the vectors in the order the record is written in, whatever order the server hands it back in.

A single node of Qdrant returns the metadata of a collection with its keys in the order they were written; a cluster returns them in
an order of its own, and the messages of the refusals then changed from one run to the next.
"""

import itertools

import pytest

from app.repositories.qdrant.schema import (
    IDENTITY_ORDER,
    _describe_identity,
    embedder_identity,
)

WRITTEN = "provider TensorRT, model BAAI/bge-small-en-v1.5, dimensions 384, precision fp32"


@pytest.mark.parametrize("keys", list(itertools.permutations(["provider", "model", "dimensions", "precision"])))
def test_every_order_the_server_may_return_gives_the_order_the_record_is_written_in(keys):
    record = {"provider": "TensorRT", "model": "BAAI/bge-small-en-v1.5", "dimensions": 384, "precision": "fp32"}

    assert _describe_identity({key: record[key] for key in keys}) == WRITTEN


def test_the_gateway_of_a_gateway_record_comes_last_and_a_key_nobody_named_follows_sorted():
    record = {"zeta": 1, "gateway": "ollama/m", "alpha": 2, "dimensions": 3, "model": "m", "provider": "gateway"}

    assert _describe_identity(record) == "provider gateway, model m, dimensions 3, gateway ollama/m, alpha 2, zeta 1"


def test_the_order_is_the_one_embedder_identity_writes():
    written = embedder_identity(384)

    assert [key for key in IDENTITY_ORDER if key in written] == list(written)


@pytest.mark.parametrize("not_a_record", [None, "provider TensorRT", ["provider"], 7])
def test_a_record_that_is_not_a_mapping_is_named_unreadable(not_a_record):
    assert _describe_identity(not_a_record) == "an unreadable record"
