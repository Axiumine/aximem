# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""No service and no route refers to a prefix or a pooling mode: what a model needs written before a text stays in the adapters.

A search embeds its query with ``embed_query`` and a save embeds a stored text with ``generate_embedding``; which prefix a
model wants before each, and how it pools its token vectors, is the adapter's business (the settings ``EMBEDDING_QUERY_PREFIX``,
``EMBEDDING_DOCUMENT_PREFIX`` and ``EMBEDDING_POOLING``, the fields of ``ModelProfile``). A module under ``app/services/`` or
``app/routes/`` that names one of them has taken an implementation detail of a model into the layer that must not know it.
The names are read from the settings and from ``ModelProfile``, so a renamed or added one is covered without a change here.
"""

import ast
import dataclasses
import re
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.repositories.embeddings import model_profile

ROOT = Path(__file__).resolve().parents[2]
LAYERS = ("app/services", "app/routes")
SETTING_PARTS = ("PREFIX", "POOLING")
SETTING_OWNERS = ("EMBEDDING_", "RERANKING_")
PROFILE_PARTS = ("prefix", "pooling")


def has_part(name: str, parts: tuple[str, ...]) -> bool:
    return any(part in name for part in parts)


def embedding_names() -> set[str]:
    """The names of the embedding settings, of the fields of ``ModelProfile`` and of the constants of its module that
    stand for a prefix or a pooling mode."""
    settings = {
        name for name in Settings.model_fields if name.startswith(SETTING_OWNERS) and has_part(name, SETTING_PARTS)
    }
    fields = {field.name for field in dataclasses.fields(model_profile.ModelProfile) if has_part(field.name, PROFILE_PARTS)}
    # mutmut adds the mutants of a function to its module as names of their own (``x__pooling_of__mutmut_1``,
    # ``mutants_x__choose_pooling__mutmut``): not constants
    constants = {
        name for name in vars(model_profile)
        if not name.startswith("_") and "mutmut" not in name and has_part(name.lower(), PROFILE_PARTS)
    }
    return settings | fields | constants


def spelled(node: ast.AST, names: set[str]) -> list[str]:
    """What ``node`` spells that may be one of ``names``: its identifier, or for a string the whole text when it is one
    (``getattr(profile, "pooling")``) and otherwise each setting name in it (``"EMBEDDING_POOLING"``). A word of prose
    (``"a pooling of connections"``) is not a mention."""
    match node:
        case (
            ast.Name(id=name) | ast.Attribute(attr=name) | ast.keyword(arg=str() as name) | ast.arg(arg=name)
            | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name)
        ):
            return [name]
        case ast.alias(name=name, asname=alias):
            return [name.rsplit(".", 1)[-1], alias or ""]
        case ast.Constant(value=str() as text):
            settings = sorted(name for name in names if name.isupper())
            return [text] if text in names else re.findall(r"\b(" + "|".join(map(re.escape, settings)) + r")\b", text)
        case _:
            return []


def mentions(source: str, names: set[str]) -> list[tuple[int, str]]:
    """The (line, name) of every place ``source`` names one of ``names``: as a variable, an attribute, a keyword argument,
    a parameter, a definition, an import or a string."""
    found = [(node.lineno, name) for node in ast.walk(ast.parse(source)) for name in spelled(node, names) if name in names]
    return sorted(found)


def sources() -> list[Path]:
    return sorted(path for layer in LAYERS for path in (ROOT / layer).rglob("*.py"))


def test_the_names_of_a_prefix_and_of_a_pooling_mode_are_read_from_the_settings_and_the_profile():
    assert embedding_names() == {
        "EMBEDDING_QUERY_PREFIX", "EMBEDDING_DOCUMENT_PREFIX", "EMBEDDING_POOLING",
        "query_prefix", "document_prefix", "pooling", "POOLING_CHOICES", "POOLING_FLAGS",
    }


def test_the_scan_reaches_the_services_and_the_routes():
    scanned = {path.relative_to(ROOT).as_posix() for path in sources()}

    assert {"app/services/memory_service.py", "app/services/re_embedding_service.py"} <= scanned
    assert {"app/routes/mcp/meta_tools.py", "app/routes/cli/parser.py"} <= scanned


@pytest.mark.parametrize(("source", "found"), [
    ("x = settings.EMBEDDING_QUERY_PREFIX", [(1, "EMBEDDING_QUERY_PREFIX")]),
    ("EMBEDDING_POOLING = 1", [(1, "EMBEDDING_POOLING")]),
    ("profile.query_prefix", [(1, "query_prefix")]),
    ("f(document_prefix='x')", [(1, "document_prefix")]),
    ("def f(pooling): ...", [(1, "pooling")]),
    ("async def pooling(): ...", [(1, "pooling")]),
    ("class POOLING_CHOICES: ...", [(1, "POOLING_CHOICES")]),
    ("from app.repositories.embeddings.model_profile import POOLING_CHOICES", [(1, "POOLING_CHOICES")]),
    ("import model_profile as query_prefix", [(1, "query_prefix")]),
    ("getattr(settings, 'EMBEDDING_POOLING')", [(1, "EMBEDDING_POOLING")]),
    ("getattr(profile, 'query_prefix')", [(1, "query_prefix")]),
    ("name = 'the setting EMBEDDING_QUERY_PREFIX is read'", [(1, "EMBEDDING_QUERY_PREFIX")]),
    ("a = 1\nb = profile.pooling", [(2, "pooling")]),
])
def test_the_scan_finds_every_way_a_module_can_name_one(source, found):
    assert mentions(source, embedding_names()) == found


@pytest.mark.parametrize("source", [
    "tempfile.mkstemp(dir=target, prefix='x.', suffix='.tmp')",
    "settings.QDRANT_COLLECTION_PREFIX",
    "path.removeprefix('/')",
    "name = 'a pooling of connections'",
    "name = 'the query_prefix of a url'",
    "name = 'EMBEDDING_MODEL'",
    "name = 'MY_EMBEDDING_POOLING_X'",
])
def test_the_scan_leaves_alone_a_word_that_only_looks_like_one(source):
    assert mentions(source, embedding_names()) == []


def test_no_service_and_no_route_names_a_prefix_or_a_pooling_mode():
    names = embedding_names()

    found = {
        path.relative_to(ROOT).as_posix(): hits
        for path in sources() if (hits := mentions(path.read_text(encoding="utf-8"), names))
    }

    assert found == {}
