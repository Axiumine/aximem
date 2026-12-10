# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Record the fixture of one model of the matrix: ``tests/fixtures/models/<slug>.json``.

    flock /dev/shm/aximem-gpu.lock uv run python -m scripts.record_model_fixture \\
        BAAI/bge-small-en-v1.5 --kind embedder
    uv run python -m scripts.record_model_fixture \\
        Xenova/ms-marco-MiniLM-L-12-v2 --kind reranker --no-gpu-memory

The model is fetched into the model directory of the settings if it is not there (the same files,
at the same pinned revision, that the engine is built from), run on the CPU in fp32 by ONNX
Runtime (``scripts/model_reference.py``) over the texts of ``scripts/model_matrix_texts.py``, and
the answers are written with the facts the matrix tests compare the GPU engine with: the profile
the model is expected to resolve to, the pad token, the special tokens, the size limit and the
SHA-256 of the ONNX file. The GPU memory is measured by building the engine once at the default
largest batch (so it needs the GPU: run it under the lock of the gates, as above;
``--no-gpu-memory`` keeps the number of the fixture that is there). A model is added to the
matrix by adding its entry to ``SUPPORTED_MODELS`` (a model of the default profile needs none)
and recording its fixture.

Check what the recorder wrote before committing it: it records the profile that the code
resolves, so a wrong prefix or a wrong pooling in the table of supported models is recorded as
it is; the retrieval pairs of the matrix are what catches that.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path
from typing import Any

from scripts.model_matrix_texts import (
    GOLDEN_TEXTS,
    LONG_TEXT,
    RELEVANCE_PAIRS,
    RETRIEVAL_PAIRS,
)
from scripts.model_reference import (
    EmbedderReference,
    RerankerReference,
    graph_inputs,
    tokenizer_facts,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "models"
# A component is stored to 1e-8: far below the 1e-4 of a cosine that the matrix tolerates
DECIMALS = 8
# The room the server keeps for a query when it sizes a memory for the reranker
# (MEMORY_QUERY_RESERVED_TOKENS, 64 by default)
QUERY_RESERVE = 64
LISTS_ON_ONE_LINE = ("golden", "pairs")
MIB = 1024**2


def slug_of(repository: str) -> str:
    """The name of the fixture of a repository, the way the model directory is named."""
    return repository.replace("/", "--")


def rounded(values: list[float]) -> list[float]:
    return [round(value, DECIMALS) for value in values]


def prefix_tokens(tokenizer_path: Path, prefix: str) -> int:
    """How many tokens a prefix takes of the window, without the special tokens."""
    from tokenizers import Tokenizer

    if not prefix:
        return 0
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    return len(tokenizer.encode(prefix, add_special_tokens=False).ids)


def profile_record(profile: Any, graph: list[str], external_data: bool) -> dict[str, Any]:
    """The profile as the fixture holds it: what the code resolves, but the inputs and the
    external data as the model itself says."""
    record = dataclasses.asdict(profile)
    del record["repository"], record["revision"]
    return {**record, "input_names": graph, "external_data": external_data}


def embedder_entries(files: Any, profile: Any) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """The golden vectors (the document side and the query side of each text) and the pairs."""
    reference = EmbedderReference(files.onnx, files.tokenizer, profile)
    golden = [
        {
            "text": text,
            "vector": rounded(reference.vector(text, profile.document_prefix)),
            "query_vector": rounded(reference.vector(text, profile.query_prefix)),
        }
        for text in [*GOLDEN_TEXTS, LONG_TEXT]
    ]
    return golden, [{"query": query, "passage": passage} for query, passage in RETRIEVAL_PAIRS]


def reranker_entries(files: Any, profile: Any) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """The golden scores: a relevant and an irrelevant passage for each query, and one passage
    far beyond the window."""
    reference = RerankerReference(files.onnx, files.tokenizer, profile)
    scored = [
        (query, passage)
        for query, relevant, irrelevant in RELEVANCE_PAIRS
        for passage in (relevant, irrelevant)
    ]
    scored.append((RELEVANCE_PAIRS[0][0], LONG_TEXT))
    golden = [
        {"query": query, "passage": passage, "score": round(reference.score(query, passage), 6)}
        for query, passage in scored
    ]
    pairs = [
        {"query": query, "relevant": relevant, "irrelevant": irrelevant}
        for query, relevant, irrelevant in RELEVANCE_PAIRS
    ]
    return golden, pairs


def expected_limit(kind: str, profile: Any, facts: dict[str, Any], tokenizer: Path) -> int:
    """The most tokens of a memory that the model reads in full: its window less what the model
    itself adds around the text and what the server keeps."""
    if kind == "embedder":
        around = facts["single_special_tokens"] + prefix_tokens(tokenizer, profile.document_prefix)
        return int(profile.window - around)
    return int(profile.window - QUERY_RESERVE - facts["pair_special_tokens"])


def licence_of(repository: str) -> str:
    """The licence the Hugging Face card of the repository declares."""
    from huggingface_hub import HfApi

    try:
        card = HfApi().model_info(repository, timeout=20).card_data
    except Exception as exc:  # any failure to read the card is told to the user
        raise SystemExit(f"cannot read the card of {repository} ({exc}): pass --licence") from exc
    declared = getattr(card, "license", None)
    if not isinstance(declared, str) or not declared:
        raise SystemExit(f"{repository} declares no licence on its card: pass --licence")
    return declared


def measured_gpu_memory_mib(kind: str, repository: str, width: int) -> int:
    """The GPU memory the engine holds once built at the default largest batch, in MiB (the CUDA
    context is shared by every engine and is not counted)."""
    from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter
    from app.repositories.embeddings.tensorrt_reranker import TensorRTRerankAdapter
    from app.repositories.embeddings.tensorrt_runtime import (
        cuda_context_handle,
        process_gpu_bytes,
    )

    cuda_context_handle()  # the context exists before the first reading
    before = process_gpu_bytes()
    adapter: Any
    if kind == "embedder":
        adapter = TensorRTEmbeddingsAdapter(model=repository, dimensions=width)
    else:
        adapter = TensorRTRerankAdapter(model=repository)
    try:
        after = process_gpu_bytes()
    finally:
        adapter.close()
    if before is None or after is None:
        raise SystemExit("NVML cannot say how much GPU memory this process holds")
    return math.ceil((after - before) / MIB)


def build_fixture(repository: str, kind: str, licence: str | None) -> dict[str, Any]:
    """The fixture of ``repository`` (an embedder or a reranker): the answers of the CPU
    reference and the facts around them, without the GPU memory."""
    from app.config.settings import settings
    from app.repositories.embeddings.supported_models import profile_for
    from app.repositories.embeddings.tensorrt_model import PINNED_REVISIONS, fetch_model

    embedder = kind == "embedder"
    setting = "EMBEDDING_MODEL" if embedder else "RERANKING_MODEL"
    directory = settings.EMBEDDING_MODEL_DIR if embedder else settings.RERANKING_MODEL_DIR
    revision = PINNED_REVISIONS.get(repository, "main")
    files = fetch_model(repository, directory, setting)
    profile = profile_for(repository, revision)
    golden, pairs = (embedder_entries if embedder else reranker_entries)(files, profile)
    facts = tokenizer_facts(files.tokenizer)
    external = (files.directory / "onnx" / "model.onnx_data").is_file()
    record = profile_record(profile, graph_inputs(files.onnx), external)
    if embedder:
        record["native_dims"] = len(golden[0]["vector"])
    return {
        "slug": slug_of(repository),
        "kind": kind,
        "repository": repository,
        "revision": revision,
        "onnx_sha256": files.onnx_sha256,
        "licence": licence or licence_of(repository),
        "profile": record,
        "tokenizer": facts,
        "golden": golden,
        "pairs": pairs,
        "expected_limit": expected_limit(kind, profile, facts, files.tokenizer),
    }


def dump(fixture: dict[str, Any]) -> str:
    """The fixture as JSON, with one line for each entry of a list of texts and vectors (a
    vector on lines of its own would take thousands of them)."""
    lines = ["{"]
    for index, (key, value) in enumerate(fixture.items()):
        comma = "," if index < len(fixture) - 1 else ""
        if key in LISTS_ON_ONE_LINE:
            body = ",\n".join(f"    {json.dumps(entry)}" for entry in value)
            lines.append(f"  {json.dumps(key)}: [\n{body}\n  ]{comma}")
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value)}{comma}")
    return "\n".join([*lines, "}"]) + "\n"


def kept_gpu_memory(path: Path) -> int | None:
    """The GPU memory of the fixture that is already there, when the engine is not built again."""
    if not path.is_file():
        return None
    kept = json.loads(path.read_text(encoding="utf-8")).get("gpu_memory_mib")
    return kept if isinstance(kept, int) else None


def parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.record_model_fixture",
        description=(__doc__ or "").split("\n\n", maxsplit=1)[0],
    )
    parser.add_argument("repository", help="the repository id, as EMBEDDING_MODEL names it")
    parser.add_argument("--kind", choices=("embedder", "reranker"), required=True)
    parser.add_argument("--licence", help="the licence (default: the one of the Hugging Face card)")
    parser.add_argument(
        "--no-gpu-memory",
        action="store_true",
        help="do not build the engine: keep the memory of the fixture that is there",
    )
    parser.add_argument("--out", type=Path, default=FIXTURE_DIR, help="the fixture directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    path = args.out / f"{slug_of(args.repository)}.json"
    fixture = build_fixture(args.repository, args.kind, args.licence)
    if args.no_gpu_memory:
        memory = kept_gpu_memory(path)
    else:
        width = fixture["profile"].get("native_dims") or 0
        memory = measured_gpu_memory_mib(args.kind, args.repository, width)
    if memory is not None:
        fixture["gpu_memory_mib"] = memory
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump(fixture), encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
