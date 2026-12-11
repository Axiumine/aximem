# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The table of supported models: every line is a complete profile, and the lines are the ones the survey found."""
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


@pytest.mark.parametrize("repository", sorted(supported_models.SUPPORTED_MODELS))
def test_every_line_of_the_table_is_a_complete_profile_named_for_its_repository(repository):
    line = supported_models.SUPPORTED_MODELS[repository]

    assert line.repository == repository
    assert line.native_dims is not None
    assert line.native_dims > 0
    assert line.window >= SMALLEST_WINDOW
    assert line.pooling in POOLING_CHOICES
    assert all(0 < dims <= line.native_dims for dims in line.matryoshka_dims)
    assert line.truncation_layer_norm <= bool(line.matryoshka_dims)  # a layer norm only comes with a cut
    assert line.revision is None  # a pin is in the model files, not in the table
    assert line.input_names == DEFAULT_INPUT_NAMES  # the inputs are the engine's to say


def test_the_table_lists_the_bge_models_with_cls_pooling_and_no_prefix():
    bge = {name: line for name, line in supported_models.SUPPORTED_MODELS.items() if "-en-v1.5" in name}

    assert {name: line.native_dims for name, line in bge.items()} == {
        "BAAI/bge-small-en-v1.5": 384, "BAAI/bge-base-en-v1.5": 768, "BAAI/bge-large-en-v1.5": 1024,
        "Xenova/bge-small-en-v1.5": 384,
    }
    assert all((line.pooling, line.normalize, line.query_prefix, line.document_prefix, line.window, line.matryoshka_dims)
               == ("cls", True, "", "", 512, ()) for line in bge.values())


def test_the_table_lists_the_e5_models_with_mean_pooling_and_the_two_prefixes():
    e5 = {name: line for name, line in supported_models.SUPPORTED_MODELS.items() if "e5" in name}

    assert {name: line.native_dims for name, line in e5.items()} == {
        "intfloat/e5-small-v2": 384, "intfloat/e5-base-v2": 768, "intfloat/e5-large-v2": 1024,
        "intfloat/multilingual-e5-small": 384, "intfloat/multilingual-e5-base": 768,
        "intfloat/multilingual-e5-large": 1024, "Xenova/e5-small-v2": 384,
    }
    assert all((line.pooling, line.normalize, line.query_prefix, line.document_prefix, line.window, line.matryoshka_dims)
               == ("mean", True, "query: ", "passage: ", 512, ()) for line in e5.values())


def test_the_table_lists_nomic_with_its_prefixes_widths_and_layer_norm():
    assert supported_models.SUPPORTED_MODELS[NOMIC] == ModelProfile(
        repository=NOMIC, pooling="mean", normalize=False, query_prefix="search_query: ",
        document_prefix="search_document: ", window=2048, native_dims=768,
        matryoshka_dims=(768, 512, 256, 128, 64), truncation_layer_norm=True,
    )


def test_the_table_lists_the_other_sentence_transformers_models_as_their_cards_and_files_say():
    table = supported_models.SUPPORTED_MODELS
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
    assert table["BAAI/bge-m3"] == ModelProfile(repository="BAAI/bge-m3", pooling="cls", window=8192, native_dims=1024)


def test_the_table_has_exactly_these_models():
    assert sorted(supported_models.SUPPORTED_MODELS) == sorted([
        "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5", "Xenova/bge-small-en-v1.5",
        "intfloat/e5-small-v2", "intfloat/e5-base-v2", "intfloat/e5-large-v2", "intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-base", "intfloat/multilingual-e5-large", "Xenova/e5-small-v2", NOMIC,
        "mixedbread-ai/mxbai-embed-large-v1", "Snowflake/snowflake-arctic-embed-m-v1.5",
        "sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2", "BAAI/bge-m3",
    ])


def test_a_model_of_the_table_without_files_gets_the_window_of_its_line_and_the_cap_still_applies():
    entry = supported_models.SUPPORTED_MODELS["sentence-transformers/all-MiniLM-L6-v2"]

    assert resolve_embedder_profile(Path("/nonexistent"), entry.repository, entry).profile.window == 256
    assert resolve_embedder_profile(Path("/nonexistent"), entry.repository, entry, window_cap=64).profile.window == 64
