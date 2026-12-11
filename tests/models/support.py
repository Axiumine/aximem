# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What the tests of the model matrix share: the models to run, the tolerances, and how a model is built and observed.

The matrix has no test code of its own for a model. A model is in it when its fixture (``tests/fixtures/models/<slug>.json``,
recorded by ``scripts/record_model_fixture.py`` from the CPU fp32 reference) exists, and the tests of this directory run once for
each fixture of their kind. Everything that depends on how an adapter is built or observed is here, so that a change of an adapter
is followed in one file.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from app.models.memory_models import MemoryCreate
from app.repositories.embeddings.supported_models import profile_for
from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbeddingsAdapter
from app.repositories.embeddings.tensorrt_reranker import TensorRTRerankAdapter
from app.repositories.embeddings.tensorrt_runtime import (
    cuda_context_handle,
    process_gpu_bytes,
)
from tests import model_fixtures

DEFAULT_EMBEDDER = "BAAI--bge-small-en-v1.5"
DEFAULT_RERANKER = "Xenova--ms-marco-MiniLM-L-12-v2"

# An embedding of the engine must have a cosine of at least this with the reference of the model (ONNX Runtime, CPU, fp32). The
# two differ only in the order of the fp32 reductions: measured on bge-small-en-v1.5 the cosine is 1.0 to eight digits and a
# component differs by 1.7e-7 at most. A defect of the path (a wrong pooling, a missing prefix, a window not applied) moves the
# cosine by 1e-3 or more.
COSINE_MIN = 0.9999

# A reranker score (the raw logit, about -12 to 10) must be within this of the reference. Measured on ms-marco-MiniLM-L-12-v2 the
# engine differs by 8.3e-6 at most from the reference, which is itself stored to 1e-6; a defect of the path (the pad token, a pair
# cut on the wrong side, a layout read the wrong way) moves a score by 1e-1 or more. A model is held to this and is never given a
# tolerance of its own: one that does not reach it stays off the list.
RERANK_SCORE_TOLERANCE = 1e-3

# The GPU memory an engine holds (the number of the table of supported models) may differ by this share, or by the floor, from
# the fixture: tactics differ a little between two builds of one engine (measured 370 and 370 MiB, 702 and 706 MiB).
GPU_MEMORY_SHARE = 0.2
GPU_MEMORY_FLOOR_MIB = 32


def fixture_slugs(kind: str) -> list[str]:
    """The slugs of the fixtures of ``kind`` (``embedder`` or ``reranker``): the models the matrix runs."""
    return [slug for slug in model_fixtures.slugs() if model_fixtures.load(slug)["kind"] == kind]


def pair_ids() -> list[tuple[str, str]]:
    """The embedder and reranker pairs that run end to end: the default pair, each embedder with the default reranker and the
    default embedder with each reranker. Every model is in a pair, and the number of pairs grows with the number of models."""
    embedders, rerankers = fixture_slugs("embedder"), fixture_slugs("reranker")
    return (
        [(DEFAULT_EMBEDDER, DEFAULT_RERANKER)]
        + [(slug, DEFAULT_RERANKER) for slug in embedders if slug != DEFAULT_EMBEDDER]
        + [(DEFAULT_EMBEDDER, slug) for slug in rerankers if slug != DEFAULT_RERANKER]
    )


def cosine(left: list[float] | np.ndarray, right: list[float] | np.ndarray) -> float:
    first, second = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    return float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))


def resolved_profile(adapter: Any, fixture: dict[str, Any]) -> Any:
    """The profile an adapter runs with: the one it holds, else the one the code resolves for the repository.

    A reranker that has read the layout of its logits from the engine (``adapter.logits``) says it there.
    """
    held = getattr(adapter, "profile", None)
    profile = held or profile_for(fixture["repository"], fixture["revision"])
    layout = getattr(adapter, "logits", None)
    profile = replace(profile, logits=layout) if isinstance(layout, str) else profile
    if held is None:  # an adapter without a profile still knows what its engine takes
        profile = replace(profile, input_names=tuple(adapter._engine.input_names))
    return profile


def profile_differences(
    expected: dict[str, Any], actual: Any, ignore: tuple[str, ...] = (),
) -> dict[str, tuple[Any, Any]]:
    """The fields of the fixture's profile that the resolved one does not have, as (fixture, resolved).

    The width of the vector (``native_dims``) is held by the golden vectors; a profile that does not know it yet is not a
    difference. The inputs are the same whatever their order, and ``ignore`` names the fields that are left out.
    """
    found = {}
    for name, wanted in expected.items():
        have = getattr(actual, name)
        have = list(have) if isinstance(have, tuple) else have
        want = sorted(wanted) if name == "input_names" else wanted
        have = sorted(have) if name == "input_names" else have
        if name not in ignore and have != want and not (name == "native_dims" and have is None):
            found[name] = (want, have)
    return found


def within_gpu_memory(measured_mib: float, recorded_mib: int) -> bool:
    return abs(measured_mib - recorded_mib) <= max(GPU_MEMORY_FLOOR_MIB, GPU_MEMORY_SHARE * recorded_mib)


class _Lines(logging.Handler):
    """The messages of the records it is given."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@contextmanager
def logged(name: str = "app.repositories.embeddings") -> Iterator[list[str]]:
    """The INFO messages that the loggers under ``name`` write inside the block."""
    logger = logging.getLogger(name)
    handler, level = _Lines(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield handler.lines
    finally:
        logger.setLevel(level)
        logger.removeHandler(handler)


@dataclass
class Built:
    """A model of the matrix, built the way the server builds it, and what building it showed."""

    fixture: dict[str, Any]
    adapter: Any
    log: list[str]
    memory_mib: float

    def close(self) -> None:
        self.adapter.close()


def _build(fixture: dict[str, Any], make: Callable[[], Any]) -> Built:
    """Build an adapter, with the lines it logs and the GPU memory its engine holds (the CUDA context is not counted)."""
    cuda_context_handle()
    before = process_gpu_bytes()
    with logged() as lines:
        adapter = make()
    after = process_gpu_bytes()
    assert before is not None
    assert after is not None
    return Built(fixture, adapter, lines, (after - before) / 1024**2)


def build_embedder(fixture: dict[str, Any], width: int | None = None) -> Built:
    """The embedder of a model at its native width, or at ``width``."""
    wide = width or fixture["profile"]["native_dims"]
    return _build(fixture, lambda: TensorRTEmbeddingsAdapter(model=fixture["repository"], dimensions=wide))


def build_reranker(fixture: dict[str, Any]) -> Built:
    return _build(fixture, lambda: TensorRTRerankAdapter(model=fixture["repository"]))


def one_token_word(counter: Any) -> str:
    """A word that the model's tokenizer counts as a single token, so that a text of ``n`` of them has ``n`` tokens."""
    for word in ("a", "i", "of", "to", "in", "is", "it", "on", "at", "go"):  # short: a memory holds 2,000 characters at most
        if counter.count_tokens([word]) == [1] and counter.count_tokens([f"{word} {word}"]) == [2]:
            return word
    raise AssertionError("the tokenizer has none of the common words as a single token")


def memory_of_size(counter: Any, target: int, reads: Callable[[MemoryCreate], str]) -> MemoryCreate:
    """A valid memory whose text ``reads`` has exactly ``target`` tokens under ``counter`` (the model that reads it)."""
    word = one_token_word(counter)
    fields: dict[str, Any] = {
        "title": "Limit", "context": "Boundary", "keywords": ["k"], "tags": ["t"], "importance": 5,
    }
    count = target
    for _ in range(4):  # a word is one token, so each correction moves the size by as much as it asks
        memory = MemoryCreate(content=" ".join([word] * count), **fields)
        count += target - counter.count_tokens([reads(memory)])[0]
    memory = MemoryCreate(content=" ".join([word] * count), **fields)
    assert counter.count_tokens([reads(memory)]) == [target]
    return memory
