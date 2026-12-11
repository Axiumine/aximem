# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The format of the model-matrix fixtures: ``tests/fixtures/models/<slug>.json``, one per supported model.

A fixture is recorded once from the model's CPU fp32 reference (ONNX Runtime on the CPU, the same tokenizer and profile) and
read by the matrix tests, which hold the GPU engine to it. ``kind`` is ``embedder`` or ``reranker``:

* ``profile``: the fields of ``ModelProfile`` the model is expected to resolve to;
* ``golden``: for an embedder, texts with the reference ``vector`` of each (``{"text", "vector"}``); for a reranker, pairs with
  the reference ``score`` of each (``{"query", "passage", "score"}``);
* ``pairs``: for an embedder, ``{"query", "passage"}`` texts whose own passage must rank first; for a reranker,
  ``{"query", "relevant", "irrelevant"}`` texts where the relevant passage must score above the irrelevant one;
* ``expected_limit``: the size limit in tokens that the documentation lists for the model.

The recorder (``scripts/record_model_fixture.py``) writes more, which the matrix tests (``tests/models``) read: ``onnx_sha256``
(the file the reference was computed from, which the engine must be built from), ``licence`` and ``gpu_memory_mib`` (the
numbers of the table of supported models), ``tokenizer`` (the pad token and the special tokens a text and a pair take) and, for
an embedder, a ``query_vector`` in each ``golden`` entry (the reference of the query side, with the query prefix). A model whose
ONNX export is in another repository (a mirror) names it in ``onnx_repository``: ``repository`` is the id a user types. A model whose
weights are in a second file has ``onnx_data_sha256``, and a model that can be cut to narrower widths has ``matryoshka``: for each
width (a string key) the document-side vectors of the first golden texts, cut to it. They are optional in the format, so a
fixture of the first form is still valid; ``incomplete`` lists what a model of the matrix lacks.
"""
import json
from pathlib import Path
from typing import Any

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "models"
KINDS = ("embedder", "reranker")
TOP_KEYS = {"slug", "kind", "repository", "revision", "profile", "golden", "pairs", "expected_limit"}
REQUIRED_EXTRA_KEYS = {"onnx_sha256", "licence", "gpu_memory_mib", "tokenizer"}
EXTRA_KEYS = REQUIRED_EXTRA_KEYS | {"onnx_data_sha256", "matryoshka", "onnx_repository"}
GOLDEN_KEYS = {"embedder": {"text", "vector"}, "reranker": {"query", "passage", "score"}}
GOLDEN_EXTRA_KEYS = {"embedder": {"query_vector"}, "reranker": set()}
TOKENIZER_KEYS = {"pad_token", "pad_id", "single_special_tokens", "pair_special_tokens"}
PAIR_KEYS = {"embedder": {"query", "passage"}, "reranker": {"query", "relevant", "irrelevant"}}


def _entry_problems(data: dict[str, Any], kind: str) -> list[str]:
    """What is wrong with the ``golden`` and ``pairs`` lists of a fixture of a known kind."""
    found: list[str] = []
    fields = (("golden", GOLDEN_KEYS[kind], GOLDEN_EXTRA_KEYS[kind]), ("pairs", PAIR_KEYS[kind], set()))
    for field, keys, extra in fields:
        entries = data.get(field)
        if not isinstance(entries, list) or not entries:
            found.append(f"{field} must be a list with at least one entry")
            continue
        wrong = (
            index for index, entry in enumerate(entries)
            if not isinstance(entry, dict) or not keys <= entry.keys() <= keys | extra
        )
        found += [f"{field}[{index}] must have exactly the keys {', '.join(sorted(keys))}" for index in wrong]
    return found


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _scalar_problems(data: dict[str, Any]) -> list[str]:
    """What is wrong with the SHA-256s, the licence, the mirror and the GPU memory, which a fixture may hold."""
    found: list[str] = [
        f"{key} must be 64 lowercase hexadecimal digits"
        for key in ("onnx_sha256", "onnx_data_sha256") if key in data and not _is_sha256(data[key])
    ]
    found += [
        f"{key} must be a non-empty string"
        for key in ("licence", "onnx_repository") if key in data and not _is_text(data[key])
    ]
    if "gpu_memory_mib" in data and not _is_positive_int(data["gpu_memory_mib"]):
        found.append("gpu_memory_mib must be a positive integer")
    return found


def _extra_problems(data: dict[str, Any]) -> list[str]:
    """What is wrong with the optional parts of a fixture that has them (the types of the numbers and of the vectors)."""
    found = _scalar_problems(data)
    tokenizer = data.get("tokenizer")
    if tokenizer is not None and (not isinstance(tokenizer, dict) or tokenizer.keys() != TOKENIZER_KEYS):
        found.append(f"tokenizer must have exactly the keys {', '.join(sorted(TOKENIZER_KEYS))}")
    golden = data["golden"] if data["kind"] == "embedder" else []
    found += [
        f"golden[{index}] query_vector must be as wide as vector" for index, entry in enumerate(golden)
        if "query_vector" in entry and len(entry["query_vector"]) != len(entry["vector"])
    ]
    return found + _matryoshka_problems(data)


def _matryoshka_problems(data: dict[str, Any]) -> list[str]:
    """What is wrong with the cut vectors of a fixture: a width and a list of vectors that are that wide."""
    cuts = data.get("matryoshka")
    if cuts is None:
        return []
    if data["kind"] != "embedder" or not isinstance(cuts, dict) or not cuts:
        return ["matryoshka must be an object with a width for each key, in an embedder"]
    return [
        f"matryoshka[{width!r}] must be vectors of that width, no more than the golden texts"
        for width, rows in cuts.items() if not _cut_is_right(width, rows, len(data["golden"]))
    ]


def _cut_is_right(width: str, rows: Any, texts: int) -> bool:
    """Whether ``rows`` are vectors of ``width`` (a number as text), not more of them than there are golden texts."""
    if not (width.isdigit() and isinstance(rows, list) and rows):
        return False
    return {len(row) for row in rows} == {int(width)} and len(rows) <= texts


def incomplete(data: dict[str, Any]) -> list[str]:
    """What a model of the matrix needs that the format leaves optional and the fixture does not hold."""
    missing = [f"missing key {key!r}" for key in sorted(REQUIRED_EXTRA_KEYS - data.keys())]
    if data.get("kind") == "embedder":
        missing += [
            f"golden[{index}] has no query_vector"
            for index, entry in enumerate(data.get("golden", [])) if "query_vector" not in entry
        ]
        profile = data.get("profile", {})
        narrower = [w for w in profile.get("matryoshka_dims", []) if w < (profile.get("native_dims") or 0)]
        if narrower and "matryoshka" not in data:
            missing.append("missing key 'matryoshka' (the profile names narrower widths)")
    return missing


def problems(data: Any) -> list[str]:
    """What is wrong with a fixture, one sentence each; an empty list when it follows the format."""
    if not isinstance(data, dict):
        return ["the fixture is not an object"]
    found = [f"missing key {key!r}" for key in sorted(TOP_KEYS - data.keys())]
    found += [f"unknown key {key!r}" for key in sorted(data.keys() - TOP_KEYS - EXTRA_KEYS)]
    kind = data.get("kind")
    if kind not in KINDS:
        return [*found, f"kind must be one of {', '.join(KINDS)}"]
    found += _entry_problems(data, kind)
    limit = data.get("expected_limit")
    if not isinstance(limit, int) or limit < 1:
        found.append("expected_limit must be a positive integer")
    return found or _extra_problems(data)


def load(slug: str) -> dict[str, Any]:
    """The fixture of one model, which must follow the format."""
    data = json.loads((FIXTURE_DIR / f"{slug}.json").read_text(encoding="utf-8"))
    if issues := problems(data):
        raise ValueError(f"fixture {slug}: {'; '.join(issues)}")
    return data


def slugs() -> list[str]:
    """The slugs of the fixtures that exist, in name order."""
    return sorted(path.stem for path in FIXTURE_DIR.glob("*.json"))
