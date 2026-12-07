# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The settings of the keyword leg: on by default, on the content and the title, and a field that cannot be searched is refused."""
import pytest
from pydantic import ValidationError

from app.config.settings import LEXICAL_SEARCH_FIELD_CHOICES, Settings


def test_the_keyword_leg_is_on_by_default_searches_the_content_and_the_dense_leg_counts_twice():
    settings = Settings(_env_file=None)

    assert settings.LEXICAL_SEARCH_ENABLED is True
    assert settings.LEXICAL_SEARCH_FIELDS == ["content"]
    assert settings.LEXICAL_SEARCH_DENSE_WEIGHT == 2.0


@pytest.mark.parametrize("weight", [0, -1.0, float("inf"), float("nan")])
def test_a_weight_that_is_not_a_positive_number_is_refused(weight):
    with pytest.raises(ValidationError, match="LEXICAL_SEARCH_DENSE_WEIGHT"):
        Settings(_env_file=None, LEXICAL_SEARCH_DENSE_WEIGHT=weight)


def test_the_fields_are_the_text_fields_of_a_memory_except_the_tags_that_the_filters_index():
    assert LEXICAL_SEARCH_FIELD_CHOICES == ("title", "content", "context", "keywords")


def test_a_field_is_lower_cased_and_trimmed_and_named_once_in_the_order_given():
    settings = Settings(_env_file=None, LEXICAL_SEARCH_FIELDS=[" Keywords", "TITLE", "keywords", "content"])

    assert settings.LEXICAL_SEARCH_FIELDS == ["keywords", "title", "content"]


def test_the_fields_come_from_the_environment_as_json(monkeypatch):
    monkeypatch.setenv("LEXICAL_SEARCH_FIELDS", '["context", "keywords"]')
    monkeypatch.setenv("LEXICAL_SEARCH_ENABLED", "false")

    settings = Settings(_env_file=None)

    assert settings.LEXICAL_SEARCH_FIELDS == ["context", "keywords"]
    assert settings.LEXICAL_SEARCH_ENABLED is False


@pytest.mark.parametrize("fields", [[], ["tags"], ["content", "no-such-field"], ["  "]])
def test_no_field_or_a_field_that_cannot_be_searched_is_refused_without_repeating_what_was_given(fields):
    with pytest.raises(ValidationError) as refused:
        Settings(_env_file=None, LEXICAL_SEARCH_FIELDS=fields)

    message = str(refused.value)
    assert "LEXICAL_SEARCH_FIELDS must name at least one of title, content, context, keywords and nothing else" in message
    assert "no-such-field" not in message
