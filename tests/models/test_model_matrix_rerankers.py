# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Every reranker of the matrix on the real GPU, held to the CPU fp32 reference of its fixture.

One engine is built for each fixture of a reranker and every test below runs on it: the engine builds and says so, it is built
from the file the reference was computed from, it resolves the profile of the fixture, the scores match the reference to
``support.RERANK_SCORE_TOLERANCE`` (a pair beyond the window included), the relevant passage scores above the irrelevant one
(which an inverted two-logit model fails), the pair's special tokens and the pad token are the tokenizer's, and the engine holds the
GPU memory the table lists. The size limit of a reranker is checked with its embedder in ``test_model_matrix_pairs.py``.
"""
import re

import pytest

from app.config.settings import settings
from app.repositories.embeddings.tensorrt_model import (
    PINNED_REVISIONS,
    fetch_model,
    model_slug,
)
from tests import model_fixtures
from tests.models import support

SLUGS = support.fixture_slugs("reranker")
BATCH = 20  # the default largest batch of a reranker engine: the candidates of a search (DENSE_SEARCH_CANDIDATES)


@pytest.fixture(scope="module", params=SLUGS)
def built(request):
    model = support.build_reranker(model_fixtures.load(request.param))
    yield model
    model.close()


def ready_line(repository):
    """What the engine of a model logs when it is ready (see ``StartupReport.summary``)."""
    return re.compile(
        r"TensorRT \d+(\.\d+)+ reranker ready in \d+\.\d\ds: engine (cache hit|rebuilt \(.+\)); "
        r".+ \(\d+ GiB\), compute capability \d+\.\d+, driver \d+(\.\d+)*; strict fp32; 1 worker\(s\); "
        rf"batches of up to {BATCH}; .+/tensorrt/{re.escape(model_slug(repository))}/[0-9a-f]{{16}}; "
        r"CUDA context 0x[0-9a-f]+; this process holds [\d.]+ GiB; the device has [\d.]+ of \d+ GiB in use",
    )


def test_the_engine_builds_and_logs_one_ready_line_that_says_what_was_built(built):
    lines = [line for line in built.log if line.startswith("TensorRT ")]

    assert lines == [built.adapter.startup.summary()]
    assert ready_line(built.fixture["repository"]).fullmatch(lines[0]), lines[0]
    assert (built.adapter.startup.role, built.adapter.startup.max_batch) == ("reranker", BATCH)
    assert (built.adapter.startup.workers, built.adapter.startup.tf32) == (1, False)


def test_the_engine_is_built_from_the_file_the_reference_was_computed_from(built):
    fixture = built.fixture

    files = fetch_model(fixture["repository"], settings.RERANKING_MODEL_DIR, "RERANKING_MODEL")

    assert files.onnx_sha256 == fixture["onnx_sha256"]
    assert getattr(files, "onnx_data_sha256", None) == fixture.get("onnx_data_sha256")
    assert fixture["revision"] == PINNED_REVISIONS.get(fixture["repository"], "main")


def test_the_model_resolves_the_profile_of_the_fixture(built):
    resolved = support.resolved_profile(built.adapter, built.fixture)

    # a reranker holds no profile: it knows its logits and its inputs, and the model's files say whether the weights are in a second one
    assert support.profile_differences(built.fixture["profile"], resolved, ignore=("external_data",)) == {}


def test_the_engine_takes_the_inputs_the_profile_names(built):
    assert sorted(built.adapter._engine.input_names) == sorted(built.fixture["profile"]["input_names"])


def test_the_scores_match_the_cpu_reference(built):
    by_query = {}
    for entry in built.fixture["golden"]:
        by_query.setdefault(entry["query"], []).append(entry)

    wrong = {}
    for query, entries in by_query.items():  # the passages of one query are scored as one batch, padded to the longest
        scores = built.adapter.score(query, [entry["passage"] for entry in entries])
        for entry, score in zip(entries, scores, strict=True):
            if abs(score - entry["score"]) > support.RERANK_SCORE_TOLERANCE:
                wrong[(query, entry["passage"][:40])] = (entry["score"], score)

    assert wrong == {}


async def test_the_relevant_passage_scores_above_the_irrelevant_one(built):
    not_above = []
    for pair in built.fixture["pairs"]:
        relevant, irrelevant = built.adapter.score(pair["query"], [pair["relevant"], pair["irrelevant"]])
        ranked = await built.adapter.rerank(pair["query"], [pair["irrelevant"], pair["relevant"]])
        if not (relevant > irrelevant and ranked[0][0] == 1):
            not_above.append((pair["query"], relevant, irrelevant))

    assert not_above == []


def test_the_pad_token_and_the_special_tokens_of_a_pair_are_the_ones_of_the_tokenizer(built):
    facts = built.fixture["tokenizer"]

    assert built.adapter._pad_id == facts["pad_id"]
    assert built.adapter.pair_special_tokens == facts["pair_special_tokens"]


def test_the_engine_holds_the_gpu_memory_the_table_lists(built):
    recorded = built.fixture["gpu_memory_mib"]

    assert support.within_gpu_memory(built.memory_mib, recorded), (built.memory_mib, recorded)
