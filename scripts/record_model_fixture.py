# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Record the fixture of one model of the matrix: ``tests/fixtures/models/<slug>.json``.

    flock /dev/shm/aximem-gpu.lock uv run python -m scripts.record_model_fixture \\
        BAAI/bge-small-en-v1.5 --kind embedder
    uv run python -m scripts.record_model_fixture \\
        Xenova/ms-marco-MiniLM-L-12-v2 --kind reranker --no-gpu-memory
    uv run python -m scripts.record_model_fixture Xenova/e5-small-v2 --kind embedder \\
        --survey /path/to/model-survey.json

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

The profile is the one that the code resolves, unless ``--survey`` names the survey of the models
(``drafts/model-survey.json``): then the pooling, the normalisation, the prefixes, the window and
the width are those that the survey read from the model's own files and card, and the revision is
the survey's, so the reference does not depend on the table of supported models. The recorder says
where the table differs, and the matrix tests then fail on the difference until it is fixed.
Without the survey, check what was written: a wrong prefix or pooling in the table is recorded as
it is, and only the retrieval pairs of the matrix catch it.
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
# The golden texts that a Matryoshka model is also cut to each of its widths on (the document side)
MATRYOSHKA_TEXTS = 4
# No window is read above this (MODEL_WINDOW_CAP, whose default keeps today's GPU memory)
WINDOW_CAP = 512


def slug_of(repository: str) -> str:
    """The name of the fixture of a repository, the way the model directory is named."""
    return repository.replace("/", "--")


def rounded(values: list[float]) -> list[float]:
    return [round(value, DECIMALS) for value in values]


def prefix_tokens(tokenizer_path: Path, prefix: str) -> int:
    """How many tokens a prefix takes of the window in front of a text, without the special tokens.

    It is what the prefix adds to a text, not what it is alone: a SentencePiece tokenizer reads "passage: "
    as three tokens (the last one the space) and "passage: hello" as two before "hello".
    """
    from tokenizers import Tokenizer

    if not prefix:
        return 0
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    sample = "hello world"
    with_prefix = tokenizer.encode(prefix + sample, add_special_tokens=False).ids
    return len(with_prefix) - len(tokenizer.encode(sample, add_special_tokens=False).ids)


def profile_record(profile: Any, graph: list[str], external_data: bool) -> dict[str, Any]:
    """The profile as the fixture holds it: what the code resolves, but the inputs and the
    external data as the model itself says."""
    record = dataclasses.asdict(profile)
    del record["repository"], record["revision"]
    return {**record, "input_names": graph, "external_data": external_data}


def embedder_entries(files: Any, profile: Any) -> dict[str, Any]:
    """The golden vectors (the document side and the query side of each text), the pairs and,
    for a model that can be cut, the vectors of the first texts at each narrower width."""
    reference = EmbedderReference(files.onnx, files.tokenizer, profile)
    golden = [
        {
            "text": text,
            "vector": rounded(reference.vector(text, profile.document_prefix)),
            "query_vector": rounded(reference.vector(text, profile.query_prefix)),
        }
        for text in [*GOLDEN_TEXTS, LONG_TEXT]
    ]
    native = len(golden[0]["vector"])
    widths = sorted((w for w in profile.matryoshka_dims if w < native), reverse=True)
    cuts = {
        str(width): [
            rounded(reference.vector(text, profile.document_prefix, width))
            for text in GOLDEN_TEXTS[:MATRYOSHKA_TEXTS]
        ]
        for width in widths
    }
    pairs = [{"query": query, "passage": passage} for query, passage in RETRIEVAL_PAIRS]
    return {"golden": golden, "pairs": pairs, **({"matryoshka": cuts} if cuts else {})}


def reranker_entries(files: Any, profile: Any) -> dict[str, Any]:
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
    return {"golden": golden, "pairs": pairs}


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


def survey_record(path: Path, repository: str) -> dict[str, Any]:
    """The record of the survey for the model that ``repository`` names: the id that a user
    types in EMBEDDING_MODEL or RERANKING_MODEL (or the mirror that holds its ONNX files)."""
    records = json.loads(path.read_text(encoding="utf-8"))
    found = [r for r in records if r["repo"] == repository] or [
        r for r in records if r["onnx_repo"] == repository
    ]
    if not found:
        raise SystemExit(f"{repository} is not in the survey {path}")
    record: dict[str, Any] = found[0]
    return record


def surveyed_profile(table: Any, record: dict[str, Any], kind: str) -> Any:
    """The profile of the table with what the survey read from the model's files: the pooling,
    the normalisation, the prefixes, the window (as far as the cap reads) and the width."""
    fields: dict[str, Any] = {}
    if isinstance(record.get("window"), int):
        fields["window"] = min(record["window"], WINDOW_CAP)
    if kind == "embedder":
        prompts = record["prompts"]
        fields |= {
            "pooling": record["pooling"],
            "normalize": record["normalize"],
            "query_prefix": prompts["query"],
            "document_prefix": prompts["document"],
            "native_dims": record["native_dims"],
        }
    else:
        fields["logits"] = record["logits"]
    return dataclasses.replace(table, **fields)


def profile_notes(table: Any, surveyed: Any) -> list[str]:
    """Where the profile of the table is not the one the survey read."""
    ours, theirs = dataclasses.asdict(table), dataclasses.asdict(surveyed)
    return [
        f"{name}: the table says {ours[name]!r}, the survey says {theirs[name]!r}"
        for name in ours
        if name not in ("repository", "revision") and ours[name] != theirs[name]
    ]


def read_survey(
    survey: Path | None, repository: str, kind: str, profile: Any, like: str | None = None,
) -> tuple[Any, str | None, str | None]:
    """The profile, the revision and the licence that the survey gives the model, each None
    (the profile as it was) when there is no survey. The notes of where the table differs go to
    standard error.

    ``like`` names a model of the survey whose profile and licence are this model's (a mirror
    that holds the same ONNX file under another id): its revision is not, so none is returned.
    """
    if survey is None:
        return profile, None, None
    from app.repositories.embeddings.supported_models import profile_for

    record = survey_record(survey, like or repository)
    surveyed = surveyed_profile(profile, record, kind)
    for note in profile_notes(profile_for(repository, record["sha"]), surveyed):
        sys.stderr.write(f"note: {note}\n")
    return surveyed, None if like else record["sha"], record["licence"].split()[0]


def build_fixture(
    repository: str, kind: str, licence: str | None, survey: Path | None = None,
    like: str | None = None,
) -> dict[str, Any]:
    """The fixture of ``repository`` (an embedder or a reranker): the answers of the CPU
    reference and the facts around them, without the GPU memory."""
    from app.config.settings import settings
    from app.repositories.embeddings import tensorrt_model
    from app.repositories.embeddings.supported_models import profile_for
    from app.repositories.embeddings.tensorrt_model import PINNED_REVISIONS, fetch_model

    embedder = kind == "embedder"
    setting = "EMBEDDING_MODEL" if embedder else "RERANKING_MODEL"
    directory = settings.EMBEDDING_MODEL_DIR if embedder else settings.RERANKING_MODEL_DIR
    revision = PINNED_REVISIONS.get(repository, "main")
    table = profile_for(repository, revision)
    profile, sha, declared = read_survey(survey, repository, kind, table, like)
    files: Any = fetch_model(repository, directory, setting)
    data_sha = getattr(files, "onnx_data_sha256", None)  # set when the weights are a second file
    entries = (embedder_entries if embedder else reranker_entries)(files, profile)
    facts = tokenizer_facts(files.tokenizer)
    described = profile_record(profile, graph_inputs(files.onnx), data_sha is not None)
    if embedder:
        described["native_dims"] = len(entries["golden"][0]["vector"])
    mirror = getattr(tensorrt_model, "ONNX_SOURCES", {}).get(repository)  # holds the ONNX files
    return {
        "slug": slug_of(repository),
        "kind": kind,
        "repository": repository,
        "revision": sha or revision,
        **({"onnx_repository": mirror} if mirror else {}),
        "onnx_sha256": files.onnx_sha256,
        **({"onnx_data_sha256": data_sha} if data_sha else {}),
        "licence": licence or declared or licence_of(repository),
        "profile": described,
        "tokenizer": facts,
        **entries,
        "expected_limit": expected_limit(kind, profile, facts, files.tokenizer),
    }


def dump(fixture: dict[str, Any]) -> str:
    """The fixture as JSON, with one line for each entry of a list of texts and vectors, and for
    each width of the cut vectors (a vector on lines of its own would take thousands of them)."""
    lines = ["{"]
    for index, (key, value) in enumerate(fixture.items()):
        comma = "," if index < len(fixture) - 1 else ""
        if key in LISTS_ON_ONE_LINE:
            body = ",\n".join(f"    {json.dumps(entry)}" for entry in value)
            lines.append(f"  {json.dumps(key)}: [\n{body}\n  ]{comma}")
        elif key == "matryoshka":
            cuts = [f"    {json.dumps(width)}: {json.dumps(rows)}" for width, rows in value.items()]
            body = ",\n".join(cuts)
            lines.append(f"  {json.dumps(key)}: {{\n{body}\n  }}{comma}")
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
    parser.add_argument("repository", help="the model id, as a user types it in EMBEDDING_MODEL")
    parser.add_argument("--kind", choices=("embedder", "reranker"), required=True)
    parser.add_argument("--licence", help="the licence (default: the survey's, else the HF card)")
    parser.add_argument(
        "--survey", type=Path, help="the survey of the models (model-survey.json): its profile",
    )
    parser.add_argument(
        "--like", help="take the profile of this survey model (the same ONNX file, another id)",
    )
    parser.add_argument(
        "--no-gpu-memory",
        action="store_true",
        help="do not build the engine: keep the memory of the fixture that is there",
    )
    parser.add_argument(
        "--memory-only",
        action="store_true",
        help="measure the GPU memory of the engine and write it into the fixture that is there",
    )
    parser.add_argument("--out", type=Path, default=FIXTURE_DIR, help="the fixture directory")
    return parser.parse_args(argv)


def write_memory(path: Path, kind: str, repository: str) -> int:
    """Measure the engine of a model and write its memory into the fixture that is there."""
    fixture = json.loads(path.read_text(encoding="utf-8"))
    width = fixture["profile"].get("native_dims") or 0
    fixture["gpu_memory_mib"] = measured_gpu_memory_mib(kind, repository, width)
    path.write_text(dump(fixture), encoding="utf-8")
    print(f"wrote {path}: {fixture['gpu_memory_mib']} MiB")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    path = args.out / f"{slug_of(args.repository)}.json"
    if args.memory_only:
        return write_memory(path, args.kind, args.repository)
    fixture = build_fixture(
        args.repository, args.kind, args.licence, args.survey, args.like,
    )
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
