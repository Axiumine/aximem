# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Every embedder of the matrix on the real GPU, held to the CPU fp32 reference of its fixture.

One engine is built for each fixture of an embedder (``tests/fixtures/models/*.json``, ``kind`` ``embedder``) and every test below
runs on it: the engine builds and says so, it is built from the file the reference was computed from, it resolves the profile of
the fixture, the vectors of stored texts and of queries match the reference (``support.COSINE_MIN``), the prefixes are applied,
each query of ten ranks its own passage first, the pad and special tokens are the tokenizer's, the size limit is the number of the
documentation, and the engine holds the GPU memory the table of supported models lists. A model is added by recording its fixture:
there is no test code to write.
"""
import re

import numpy as np
import pytest

from app.config.settings import settings
from app.exceptions import TensorRTStartupError
from app.repositories.embeddings.tensorrt_model import (
    PINNED_REVISIONS,
    fetch_model,
    model_slug,
)
from app.repositories.qdrant.memory_repository import QdrantStack
from tests import model_fixtures
from tests.models import support

SLUGS = support.fixture_slugs("embedder")
BATCH = 8  # the default largest batch of an embedder engine (EMBEDDING_MAX_BATCH)


@pytest.fixture(scope="module", params=SLUGS)
def built(request):
    model = support.build_embedder(model_fixtures.load(request.param))
    yield model
    model.close()


def ready_line(repository):
    """What the engine of a model logs when it is ready (see ``StartupReport.summary``)."""
    return re.compile(
        r"TensorRT \d+(\.\d+)+ embedder ready in \d+\.\d\ds: engine (cache hit|rebuilt \(.+\)); "
        r".+ \(\d+ GiB\), compute capability \d+\.\d+, driver \d+(\.\d+)*; strict fp32; 1 worker\(s\); "
        rf"batches of up to {BATCH}; .+/tensorrt/{re.escape(model_slug(repository))}/[0-9a-f]{{16}}; "
        r"CUDA context 0x[0-9a-f]+; this process holds [\d.]+ GiB; the device has [\d.]+ of \d+ GiB in use",
    )


def test_the_engine_builds_and_logs_one_ready_line_that_says_what_was_built(built):
    lines = [line for line in built.log if line.startswith("TensorRT ")]

    assert lines == [built.adapter.startup.summary()]
    assert ready_line(built.fixture["repository"]).fullmatch(lines[0]), lines[0]
    assert (built.adapter.startup.role, built.adapter.startup.max_batch) == ("embedder", BATCH)
    assert (built.adapter.startup.workers, built.adapter.startup.tf32) == (1, False)


def test_an_embedder_that_holds_a_profile_logs_it_once_with_what_the_fixture_says(built):
    profile = built.fixture["profile"]
    lines = [line for line in built.log if line.startswith("embedder profile of ")]

    assert len(lines) == (1 if hasattr(built.adapter, "profile") else 0)
    for line in lines:
        assert line.startswith(f"embedder profile of {built.fixture['repository']}: pooling {profile['pooling']}, ")
        assert f"query prefix {profile['query_prefix']!r}, document prefix {profile['document_prefix']!r}, " in line
        assert f"window {profile['window']} tokens, native width {profile['native_dims']}, " in line
        assert line.endswith(f"; vectors of {profile['native_dims']}")


def test_the_engine_is_built_from_the_file_the_reference_was_computed_from(built):
    fixture = built.fixture

    files = fetch_model(fixture["repository"], settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL")

    assert files.onnx_sha256 == fixture["onnx_sha256"]
    assert getattr(files, "onnx_data_sha256", None) == fixture.get("onnx_data_sha256")
    assert fixture["revision"] == PINNED_REVISIONS.get(fixture["repository"], "main")


def test_the_model_resolves_the_profile_of_the_fixture(built):
    resolved = support.resolved_profile(built.adapter, built.fixture)

    assert support.profile_differences(built.fixture["profile"], resolved) == {}


def test_the_engine_takes_the_inputs_the_profile_names(built):
    assert sorted(built.adapter._engine.input_names) == sorted(built.fixture["profile"]["input_names"])


async def test_the_vectors_of_stored_texts_match_the_cpu_reference(built):
    golden = built.fixture["golden"]

    vectors = await built.adapter.generate_embeddings([entry["text"] for entry in golden])

    assert len(vectors) == len(golden)
    assert {len(vector) for vector in vectors} == {built.fixture["profile"]["native_dims"]}
    worst = {
        entry["text"][:40]: support.cosine(vector, entry["vector"])
        for entry, vector in zip(golden, vectors, strict=True)
        if support.cosine(vector, entry["vector"]) < support.COSINE_MIN
    }
    assert worst == {}
    if built.fixture["profile"]["normalize"]:
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1.0, abs=1e-6)


async def test_the_vectors_of_queries_match_the_cpu_reference(built):
    worst = {}
    for entry in built.fixture["golden"]:
        vector = await built.adapter.embed_query(entry["text"])
        if support.cosine(vector, entry["query_vector"]) < support.COSINE_MIN:
            worst[entry["text"][:40]] = support.cosine(vector, entry["query_vector"])

    assert worst == {}


async def test_the_prefixes_are_applied_when_the_model_has_them_and_only_then(built):
    profile = built.fixture["profile"]
    prefixed = profile["query_prefix"] != profile["document_prefix"]
    golden = built.fixture["golden"]
    reference_differs = [support.cosine(e["vector"], e["query_vector"]) < support.COSINE_MIN for e in golden]
    engine_differs = []
    for entry in golden:
        document = await built.adapter.generate_embedding(entry["text"])
        query = await built.adapter.embed_query(entry["text"])
        engine_differs.append(support.cosine(document, query) < support.COSINE_MIN)

    assert engine_differs == reference_differs  # the engine separates the two sides exactly where the reference does
    if prefixed:
        assert sum(reference_differs) >= len(golden) - 1  # the prefix moves every text, a long one perhaps not enough
    else:
        assert not any(reference_differs)


async def test_each_width_the_model_can_be_cut_to_gives_the_cpu_reference_and_no_other_is_accepted(built):
    fixture = built.fixture
    profile = fixture["profile"]
    cuts = fixture.get("matryoshka", {})
    texts = [entry["text"] for entry in fixture["golden"]]
    wrong = {}
    for width, rows in cuts.items():
        narrow = support.build_embedder(fixture, int(width))
        try:
            vectors = await narrow.adapter.generate_embeddings(texts[:len(rows)])
        finally:
            narrow.close()
        wrong |= {
            (width, text[:30]): support.cosine(vector, row) for text, vector, row in zip(texts, vectors, rows, strict=False)
            if support.cosine(vector, row) < support.COSINE_MIN
        }

    narrower = sorted((w for w in profile["matryoshka_dims"] if w < profile["native_dims"]), reverse=True)
    assert sorted(map(int, cuts), reverse=True) == narrower
    assert wrong == {}
    with pytest.raises(TensorRTStartupError, match="EMBEDDING_DIMENSIONS"):  # one below the width is no width of the model
        support.build_embedder(fixture, profile["native_dims"] - 1)


async def test_each_query_ranks_its_own_passage_first(built):
    pairs = built.fixture["pairs"]

    passages = await built.adapter.generate_embeddings([pair["passage"] for pair in pairs])  # more than one batch of the engine
    queries = [await built.adapter.embed_query(pair["query"]) for pair in pairs]

    scores = np.array(queries) @ np.array(passages).T
    ranks = [int((scores[index] > scores[index][index]).sum()) for index in range(len(pairs))]
    assert len(pairs) == 10
    assert ranks == [0] * len(pairs)  # the passages that score above the query's own


def test_the_pad_token_and_the_special_tokens_are_the_ones_of_the_tokenizer(built):
    facts = built.fixture["tokenizer"]

    assert built.adapter._pad_id == facts["pad_id"]
    assert built.adapter.text_special_tokens == facts["single_special_tokens"]


async def test_the_size_limit_is_the_number_of_the_fixture_and_the_start_up_line_tells_it(built):
    stack = QdrantStack.from_settings()
    try:
        limit = stack.memory_repository(built.adapter).size_limit()
    finally:
        await stack.close()

    expected = built.fixture["expected_limit"]
    assert (limit.embedder, limit.reranker) == (expected, None)
    assert limit.startup_line() == f"memory size limit: {expected} tokens, counted with the embedder's tokenizer"


def test_the_engine_holds_the_gpu_memory_the_table_lists(built):
    recorded = built.fixture["gpu_memory_mib"]

    assert support.within_gpu_memory(built.memory_mib, recorded), (built.memory_mib, recorded)
