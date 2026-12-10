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
"""
import json
from pathlib import Path
from typing import Any

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "models"
KINDS = ("embedder", "reranker")
TOP_KEYS = {"slug", "kind", "repository", "revision", "profile", "golden", "pairs", "expected_limit"}
GOLDEN_KEYS = {"embedder": {"text", "vector"}, "reranker": {"query", "passage", "score"}}
PAIR_KEYS = {"embedder": {"query", "passage"}, "reranker": {"query", "relevant", "irrelevant"}}


def _entry_problems(data: dict[str, Any], kind: str) -> list[str]:
    """What is wrong with the ``golden`` and ``pairs`` lists of a fixture of a known kind."""
    found: list[str] = []
    for field, keys in (("golden", GOLDEN_KEYS[kind]), ("pairs", PAIR_KEYS[kind])):
        entries = data.get(field)
        if not isinstance(entries, list) or not entries:
            found.append(f"{field} must be a list with at least one entry")
            continue
        wrong = (index for index, entry in enumerate(entries) if not isinstance(entry, dict) or entry.keys() != keys)
        found += [f"{field}[{index}] must have exactly the keys {', '.join(sorted(keys))}" for index in wrong]
    return found


def problems(data: Any) -> list[str]:
    """What is wrong with a fixture, one sentence each; an empty list when it follows the format."""
    if not isinstance(data, dict):
        return ["the fixture is not an object"]
    found = [f"missing key {key!r}" for key in sorted(TOP_KEYS - data.keys())]
    found += [f"unknown key {key!r}" for key in sorted(data.keys() - TOP_KEYS)]
    kind = data.get("kind")
    if kind not in KINDS:
        return [*found, f"kind must be one of {', '.join(KINDS)}"]
    found += _entry_problems(data, kind)
    limit = data.get("expected_limit")
    if not isinstance(limit, int) or limit < 1:
        found.append("expected_limit must be a positive integer")
    return found


def load(slug: str) -> dict[str, Any]:
    """The fixture of one model, which must follow the format."""
    data = json.loads((FIXTURE_DIR / f"{slug}.json").read_text(encoding="utf-8"))
    if issues := problems(data):
        raise ValueError(f"fixture {slug}: {'; '.join(issues)}")
    return data


def slugs() -> list[str]:
    """The slugs of the fixtures that exist, in name order."""
    return sorted(path.stem for path in FIXTURE_DIR.glob("*.json"))
