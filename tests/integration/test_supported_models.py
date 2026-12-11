# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The table of supported models: every line is a complete profile of an embedder or a reranker, as the survey found them."""
from pathlib import Path

import pytest

from app.repositories.embeddings import supported_models
from app.repositories.embeddings.model_profile import (
    DEFAULT_INPUT_NAMES,
    POOLING_CHOICES,
    SMALLEST_WINDOW,
    ModelProfile,
    resolve_embedder_profile,
)
from tests.profile_files import NOMIC

# The names are read when the tests are collected; the lines are built inside each test (the ``table`` fixture), so that the
# mutants of the builders in ``supported_models`` (which run when a test calls them, not at import) are seen by the tests.
NAMES = supported_models.SUPPORTED_MODELS
EMBEDDERS = sorted(name for name, line in NAMES.items() if line.kind == "embedder")
RERANKERS = sorted(name for name, line in NAMES.items() if line.kind == "reranker")


@pytest.fixture
def table():
    return supported_models._table()


@pytest.mark.parametrize("repository", EMBEDDERS)
def test_every_embedder_of_the_table_is_a_complete_profile_named_for_its_repository(repository, table):
    line = table[repository]

    assert line.repository == repository
    assert line.native_dims is not None
    assert line.native_dims > 0
    assert line.window >= SMALLEST_WINDOW
    assert line.pooling in POOLING_CHOICES
    assert all(0 < dims <= line.native_dims for dims in line.matryoshka_dims)


@pytest.mark.parametrize("repository", EMBEDDERS)
def test_every_embedder_of_the_table_leaves_to_the_files_and_the_engine_what_they_say(repository, table):
    line = table[repository]

    assert line.truncation_layer_norm <= bool(line.matryoshka_dims)  # a layer norm only comes with a cut
    assert line.revision is None  # a pin is in the model files, not in the table
    assert line.input_names == DEFAULT_INPUT_NAMES  # the inputs are the engine's to say
    assert line.logits == "single"  # a layout that means nothing to an embedder stays the default


@pytest.mark.parametrize("repository", RERANKERS)
def test_every_reranker_of_the_table_names_its_repository_and_the_layout_of_its_logits(repository, table):
    line = table[repository]

    assert line.repository == repository
    assert line.kind == "reranker"
    assert line.logits == "single"  # the eight models of the survey give one score
    assert line.window == 512  # what the reranker reads, the model's own limit apart
    assert line.native_dims is None
    assert line.matryoshka_dims == ()
    assert line.query_prefix == line.document_prefix == ""
    assert line.revision is None


def test_the_table_lists_the_eight_rerankers_of_the_survey_under_the_ids_a_user_types():
    assert sorted([
        "cross-encoder/ms-marco-MiniLM-L-6-v2", "cross-encoder/ms-marco-MiniLM-L-12-v2",
        "Xenova/ms-marco-MiniLM-L-12-v2", "BAAI/bge-reranker-base", "BAAI/bge-reranker-large",
        "BAAI/bge-reranker-v2-m3", "mixedbread-ai/mxbai-rerank-base-v1", "Alibaba-NLP/gte-reranker-modernbert-base",
    ]) == RERANKERS


def test_the_rerankers_whose_weights_are_in_a_second_file_say_so(table):
    assert sorted(name for name in RERANKERS if table[name].external_data) == [
        "BAAI/bge-reranker-large", "BAAI/bge-reranker-v2-m3",
    ]


def test_the_embedders_whose_weights_are_in_a_second_file_say_so(table):
    assert sorted(name for name in EMBEDDERS if table[name].external_data) == [
        "BAAI/bge-m3", "intfloat/multilingual-e5-large",
    ]


def test_a_model_of_the_default_pair_is_in_the_table_whatever_its_kind(table):
    assert table["BAAI/bge-small-en-v1.5"].kind == "embedder"
    assert table["Xenova/ms-marco-MiniLM-L-12-v2"].kind == "reranker"


def test_the_table_lists_the_bge_models_with_cls_pooling_and_no_prefix(table):
    bge = {name: line for name, line in table.items() if "-en-v1.5" in name}

    assert {name: line.native_dims for name, line in bge.items()} == {
        "BAAI/bge-small-en-v1.5": 384, "BAAI/bge-base-en-v1.5": 768, "BAAI/bge-large-en-v1.5": 1024,
        "Xenova/bge-small-en-v1.5": 384,
    }
    assert all((line.pooling, line.normalize, line.query_prefix, line.document_prefix, line.window, line.matryoshka_dims)
               == ("cls", True, "", "", 512, ()) for line in bge.values())


def test_the_table_lists_the_e5_models_with_mean_pooling_and_the_two_prefixes(table):  # intfloat's ids: B's ONNX_SOURCES finds the graph
    e5 = {name: line for name, line in table.items() if "e5" in name}

    assert {name: line.native_dims for name, line in e5.items()} == {
        "intfloat/e5-small-v2": 384, "intfloat/e5-base-v2": 768, "intfloat/e5-large-v2": 1024,
        "intfloat/multilingual-e5-small": 384, "intfloat/multilingual-e5-base": 768,
        "intfloat/multilingual-e5-large": 1024,
    }
    assert all((line.pooling, line.normalize, line.query_prefix, line.document_prefix, line.window, line.matryoshka_dims)
               == ("mean", True, "query: ", "passage: ", 512, ()) for line in e5.values())


def test_the_table_lists_nomic_with_its_prefixes_widths_and_layer_norm(table):
    assert table[NOMIC] == ModelProfile(
        repository=NOMIC, pooling="mean", normalize=False, query_prefix="search_query: ",
        document_prefix="search_document: ", window=2048, native_dims=768,
        matryoshka_dims=(768, 512, 256, 128, 64), truncation_layer_norm=True,
    )


def test_the_table_lists_the_other_sentence_transformers_models_as_their_cards_and_files_say(table):
    instruction = "Represent this sentence for searching relevant passages: "

    assert table["mixedbread-ai/mxbai-embed-large-v1"] == ModelProfile(
        repository="mixedbread-ai/mxbai-embed-large-v1", pooling="cls", normalize=False, query_prefix=instruction,
        window=512, native_dims=1024, matryoshka_dims=(1024, 512),
    )
    assert table["Snowflake/snowflake-arctic-embed-m-v1.5"] == ModelProfile(
        repository="Snowflake/snowflake-arctic-embed-m-v1.5", pooling="cls", normalize=True, query_prefix=instruction,
        window=512, native_dims=768, matryoshka_dims=(768, 256),
    )
    assert table["sentence-transformers/all-MiniLM-L6-v2"] == ModelProfile(
        repository="sentence-transformers/all-MiniLM-L6-v2", pooling="mean", window=256, native_dims=384,
    )
    assert table["sentence-transformers/all-mpnet-base-v2"] == ModelProfile(
        repository="sentence-transformers/all-mpnet-base-v2", pooling="mean", window=384, native_dims=768,
    )
    assert table["BAAI/bge-m3"] == ModelProfile(
        repository="BAAI/bge-m3", pooling="cls", window=8192, native_dims=1024, external_data=True,
    )


def test_the_table_has_exactly_these_models(table):
    assert sorted(table) == sorted([
        "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5", "Xenova/bge-small-en-v1.5",
        "intfloat/e5-small-v2", "intfloat/e5-base-v2", "intfloat/e5-large-v2", "intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-base", "intfloat/multilingual-e5-large", NOMIC,
        "mixedbread-ai/mxbai-embed-large-v1", "Snowflake/snowflake-arctic-embed-m-v1.5",
        "sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2", "BAAI/bge-m3",
        *RERANKERS,
    ])


def test_a_model_of_the_table_without_files_gets_the_window_of_its_line_and_the_cap_still_applies(table):
    entry = table["sentence-transformers/all-MiniLM-L6-v2"]

    assert resolve_embedder_profile(Path("/nonexistent"), entry.repository, entry).profile.window == 256
    assert resolve_embedder_profile(Path("/nonexistent"), entry.repository, entry, window_cap=64).profile.window == 64
