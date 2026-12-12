# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Print the "Supported models" tables of ``docs/gpu-models.md`` from the matrix.

    uv run python -m scripts.gen_model_table
    uv run python -m scripts.gen_model_table --preview

The tables come from the fixtures of the model matrix (``tests/fixtures/models``), which the
``model-matrix`` gate holds the engines to, and from ``SUPPORTED_MODELS``: the documentation
claims no model that the gate does not run, so a model of ``SUPPORTED_MODELS`` that has no fixture
ends the command with an error and prints nothing (``--preview`` prints the tables of the models
that have one and names the others on standard error: to look at, not to paste). Paste the output
into the page by hand. The note under the tables says what the GPU memory is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from app.repositories.embeddings.supported_models import SUPPORTED_MODELS

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "models"
DEFAULT_MODELS = ("BAAI/bge-small-en-v1.5", "Xenova/ms-marco-MiniLM-L-12-v2")
EMBEDDER_HEADER = (
    "| Model | Dimensions | Window | Pooling | Query prefix | Document prefix "
    "| Size limit | Licence | GPU memory |"
)
RERANKER_HEADER = "| Model | Window | Scores | Size limit | Licence | GPU memory |"
GIB_FROM_MIB = 1024
MEMORY_NOTE = (
    "GPU memory is what the engine of the model holds at the default largest batch (8 texts for an "
    "embedder, 20 pairs for a reranker), measured by the model matrix, without the CUDA context "
    "that the engines share."
)
# How the licence ids of the Hugging Face cards are written in the table (others: as they are)
LICENCE_NAMES = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-3-clause": "BSD-3-Clause",
    "cc-by-4.0": "CC-BY-4.0",
}


def load_fixtures(directory: Path = FIXTURE_DIR) -> list[dict[str, Any]]:
    """The fixtures, the default models first and then by repository."""
    paths = sorted(directory.glob("*.json"))
    found = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    return sorted(found, key=lambda f: (f["repository"] not in DEFAULT_MODELS, f["repository"]))


def unproven(fixtures: list[dict[str, Any]]) -> list[str]:
    """The models of ``SUPPORTED_MODELS`` that the matrix does not run (they have no fixture)."""
    proven = {fixture["repository"] for fixture in fixtures}
    return sorted(set(SUPPORTED_MODELS) - proven)


def memory(mebibytes: int) -> str:
    if mebibytes >= GIB_FROM_MIB:
        return f"{mebibytes / GIB_FROM_MIB:.1f} GiB"
    return f"{mebibytes} MiB"


def licence(fixture: dict[str, Any]) -> str:
    return str(LICENCE_NAMES.get(fixture["licence"], fixture["licence"]))


def prefix(text: str) -> str:
    return f"`{text}`" if text else "none"


def name(fixture: dict[str, Any]) -> str:
    default = " (default)" if fixture["repository"] in DEFAULT_MODELS else ""
    return f"`{fixture['repository']}`{default}"


def dimensions(profile: dict[str, Any]) -> str:
    """The native width, and the narrower widths a Matryoshka model may be cut to."""
    cut = ", ".join(str(width) for width in profile["matryoshka_dims"])
    return f"{profile['native_dims']} ({cut} by truncation)" if cut else str(profile["native_dims"])


def embedder_row(fixture: dict[str, Any]) -> str:
    profile = fixture["profile"]
    cells = [
        name(fixture), dimensions(profile), str(profile["window"]), profile["pooling"].upper(),
        prefix(profile["query_prefix"]), prefix(profile["document_prefix"]),
        str(fixture["expected_limit"]), licence(fixture), memory(fixture["gpu_memory_mib"]),
    ]
    return "| " + " | ".join(cells) + " |"


def reranker_row(fixture: dict[str, Any]) -> str:
    profile = fixture["profile"]
    scores = "one logit" if profile["logits"] == "single" else "two logits (the positive class)"
    cells = [
        name(fixture), str(profile["window"]), scores, str(fixture["expected_limit"]),
        licence(fixture), memory(fixture["gpu_memory_mib"]),
    ]
    return "| " + " | ".join(cells) + " |"


def table(fixtures: list[dict[str, Any]]) -> str:
    """The two tables, embedders then rerankers, as Markdown."""
    embedders = [embedder_row(f) for f in fixtures if f["kind"] == "embedder"]
    rerankers = [reranker_row(f) for f in fixtures if f["kind"] == "reranker"]
    return "\n".join([
        "### Embedders", "", EMBEDDER_HEADER, "|---|---|---|---|---|---|---|---|---|", *embedders,
        "", "### Rerankers", "", RERANKER_HEADER, "|---|---|---|---|---|---|", *rerankers,
        "", MEMORY_NOTE,
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.gen_model_table")
    parser.add_argument("--preview", action="store_true", help="print what is proven")
    preview = parser.parse_args(argv).preview
    fixtures = load_fixtures()
    missing = unproven(fixtures)
    if missing:
        sys.stderr.write(
            f"no fixture, so the matrix does not run: {', '.join(missing)}\n"
            "record it (scripts/record_model_fixture.py) or take it off SUPPORTED_MODELS\n",
        )
        if not preview:
            return 1
    sys.stdout.write(table(fixtures) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
