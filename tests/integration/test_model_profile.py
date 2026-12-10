# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model profile and the table of supported models: today's behaviour is the default, and a bad profile is refused."""
import dataclasses

import pytest

from app.repositories.embeddings import supported_models
from app.repositories.embeddings.model_profile import (
    DEFAULT_INPUT_NAMES,
    DEFAULT_WINDOW,
    LOGITS_CHOICES,
    POOLING_CHOICES,
    SMALLEST_WINDOW,
    ModelProfile,
)

BGE = "BAAI/bge-small-en-v1.5"


def test_the_default_profile_is_what_the_server_always_did():
    profile = ModelProfile(repository=BGE)

    assert dataclasses.asdict(profile) == {
        "repository": BGE,
        "revision": None,
        "pooling": "cls",
        "normalize": True,
        "query_prefix": "",
        "document_prefix": "",
        "input_names": ("input_ids", "attention_mask", "token_type_ids"),
        "window": 512,
        "native_dims": None,
        "matryoshka_dims": (),
        "logits": "single",
        "external_data": False,
    }


def test_the_choices_and_constants_are_the_documented_ones():
    assert POOLING_CHOICES == ("cls", "mean")
    assert LOGITS_CHOICES == ("single", "pair")
    assert DEFAULT_INPUT_NAMES == ("input_ids", "attention_mask", "token_type_ids")
    assert DEFAULT_WINDOW == 512
    assert SMALLEST_WINDOW == 8


def test_a_profile_cannot_be_changed_after_it_is_made():
    profile = ModelProfile(repository=BGE)

    with pytest.raises(dataclasses.FrozenInstanceError):
        profile.pooling = "mean"  # type: ignore[misc]


@pytest.mark.parametrize("pooling", POOLING_CHOICES)
@pytest.mark.parametrize("logits", LOGITS_CHOICES)
def test_every_pooling_and_every_logit_layout_is_accepted(pooling, logits):
    profile = ModelProfile(repository=BGE, pooling=pooling, logits=logits, window=SMALLEST_WINDOW)

    assert (profile.pooling, profile.logits, profile.window) == (pooling, logits, SMALLEST_WINDOW)


def test_an_unknown_pooling_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="pooling must be one of cls, mean"):
        ModelProfile(repository=BGE, pooling="lasttoken")


def test_an_unknown_logit_layout_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="logits must be one of single, pair"):
        ModelProfile(repository=BGE, logits="triple")


def test_a_window_below_the_smallest_is_refused_with_the_number():
    with pytest.raises(ValueError, match="window must be at least 8 tokens"):
        ModelProfile(repository=BGE, window=SMALLEST_WINDOW - 1)


def test_the_table_of_supported_models_starts_empty():
    assert supported_models.SUPPORTED_MODELS == {}


def test_a_repository_that_is_not_listed_gets_the_default_profile_with_its_revision():
    assert supported_models.profile_for("owner/unlisted", "abc123") == ModelProfile(repository="owner/unlisted", revision="abc123")
    assert supported_models.profile_for("owner/unlisted").revision is None


def test_a_listed_repository_gets_its_own_profile(monkeypatch):
    mean = ModelProfile(repository="owner/mean", pooling="mean", document_prefix="passage: ")
    monkeypatch.setitem(supported_models.SUPPORTED_MODELS, "owner/mean", mean)

    assert supported_models.profile_for("owner/mean", "ignored-revision") is mean
