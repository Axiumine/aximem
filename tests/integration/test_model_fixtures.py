# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The format of the model-matrix fixtures, and that every fixture that exists follows it."""
import json

import pytest

from tests import model_fixtures

EMBEDDER = {
    "slug": "bge-small", "kind": "embedder", "repository": "BAAI/bge-small-en-v1.5", "revision": "abc",
    "profile": {"pooling": "cls"},
    "golden": [{"text": "a", "vector": [0.1, 0.2]}],
    "pairs": [{"query": "q", "passage": "p"}],
    "expected_limit": 510,
}
RERANKER = {
    "slug": "minilm", "kind": "reranker", "repository": "cross-encoder/x", "revision": "abc",
    "profile": {"logits": "single"},
    "golden": [{"query": "q", "passage": "p", "score": 1.5}],
    "pairs": [{"query": "q", "relevant": "r", "irrelevant": "i"}],
    "expected_limit": 445,
}


@pytest.mark.parametrize("fixture", [EMBEDDER, RERANKER])
def test_a_fixture_that_follows_the_format_has_no_problems(fixture):
    assert model_fixtures.problems(fixture) == []


def test_a_fixture_that_is_not_an_object_is_refused():
    assert model_fixtures.problems([]) == ["the fixture is not an object"]


def test_missing_and_unknown_keys_are_named():
    broken = {key: value for key, value in EMBEDDER.items() if key != "revision"} | {"extra": 1}

    assert model_fixtures.problems(broken) == ["missing key 'revision'", "unknown key 'extra'"]


def test_an_unknown_kind_is_refused_with_the_kinds():
    assert model_fixtures.problems(EMBEDDER | {"kind": "decoder"}) == ["kind must be one of embedder, reranker"]


@pytest.mark.parametrize("field", ["golden", "pairs"])
def test_an_empty_list_of_references_or_pairs_is_refused(field):
    assert model_fixtures.problems(EMBEDDER | {field: []}) == [f"{field} must be a list with at least one entry"]


def test_an_entry_with_the_keys_of_the_other_kind_is_refused():
    wrong = EMBEDDER | {"golden": [{"query": "q", "passage": "p", "score": 1.0}]}

    assert model_fixtures.problems(wrong) == ["golden[0] must have exactly the keys text, vector"]


@pytest.mark.parametrize("limit", [0, -1, "510", None])
def test_a_limit_that_is_not_a_positive_integer_is_refused(limit):
    assert model_fixtures.problems(EMBEDDER | {"expected_limit": limit}) == ["expected_limit must be a positive integer"]


def test_a_fixture_is_loaded_by_its_slug_and_a_bad_one_says_what_is_wrong(tmp_path, monkeypatch):
    monkeypatch.setattr(model_fixtures, "FIXTURE_DIR", tmp_path)
    (tmp_path / "bge-small.json").write_text(json.dumps(EMBEDDER), encoding="utf-8")
    (tmp_path / "broken.json").write_text(json.dumps(EMBEDDER | {"expected_limit": 0}), encoding="utf-8")

    assert model_fixtures.load("bge-small") == EMBEDDER
    assert model_fixtures.slugs() == ["bge-small", "broken"]
    with pytest.raises(ValueError, match="fixture broken: expected_limit must be a positive integer"):
        model_fixtures.load("broken")


def test_every_fixture_that_exists_follows_the_format():
    found = {}
    for slug in model_fixtures.slugs():
        path = model_fixtures.FIXTURE_DIR / f"{slug}.json"
        found[slug] = model_fixtures.problems(json.loads(path.read_text(encoding="utf-8")))

    assert {slug: issues for slug, issues in found.items() if issues} == {}
