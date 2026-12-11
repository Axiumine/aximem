# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Cross-encoder reranker that runs the model directly on TensorRT (strict fp32, NVIDIA GPU only).

Construction is the start-up warm-up: it probes the GPU, fetches the model once, builds or loads
the engine for the current fingerprint, scores one pair, logs how long that took and why the
engine was built or reused, and raises ``TensorRTStartupError`` when any step fails. Nothing
falls back to another device or provider.

The engine is built for batches of 1 to ``RERANKING_MAX_BATCH`` pairs, which follows
``DENSE_SEARCH_CANDIDATES`` (default 20) unless it is set, and sequences of 2 to 512 tokens. Larger
requests are split into chunks of the largest batch; a batch is padded to its longest pair, and
never to fewer than two tokens, so no call falls outside that profile. The largest batch sets the
GPU memory the engine reserves, and it is part of the engine's cache fingerprint.

A pair that does not fit in 512 tokens is shortened on the query side only: the query is cut at its
end and the memory is read whole. A memory of more than 508 tokens (one stored before the size limit
existed) leaves no room for even one query token, so such a pair is cut the way it always was, the
longer side first; the server refuses to store a new one.

The score of a pair is a logit of the model, and which one depends on the model: a cross-encoder
with one logit a pair gives its score in it, one with two (not relevant, relevant) gives it in the
second. The start-up reads the output the engine gives for one pair and refuses a model whose output
is neither (or that the table of supported models declares otherwise). The scores of two models are
on scales of their own, so only the order they give is meant to be compared.
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Encoding

from app.config.settings import settings
from app.exceptions import TensorRTStartupError
from app.protocols.metrics_protocol import NO_METRICS, Metrics
from app.repositories.embeddings.supported_models import SUPPORTED_MODELS
from app.repositories.embeddings.tensorrt_cache import open_engine
from app.repositories.embeddings.tensorrt_common import (
    MAX_SEQUENCE,
    MIN_SEQUENCE,
    StartupReport,
    engine_profile,
    ensure_finite,
    pad_batch,
)
from app.repositories.embeddings.tensorrt_model import (
    counting_tokenizer,
    fetch_model,
    load_tokenizer,
    model_slug,
)
from app.repositories.embeddings.tensorrt_runtime import (
    cuda_context_handle,
    gpu_memory,
    probe_gpu,
)

logger = logging.getLogger(__name__)

TYPICAL_SHAPE = (20, 336)  # pairs by tokens the engine is tuned for (the batch is capped at the largest batch)


# How the tokenizers library begins the bare ``Exception`` it raises when the query of a pair cannot
# be cut enough because the memory alone fills the window ("Truncation error: Sequence to truncate
# too short to respect the provided max_length"). It is the one failure the fallback below is for:
# anything else (a document that is not a string raises a ``TypeError``) is a bug of the caller and
# is never answered with a score.
_TRUNCATION_REFUSAL = "Truncation error"

# The layouts of the output of a cross-encoder that the reranker reads, by the shape of the output
# for one pair (the batch dimension left out): one logit, the score (as a column or alone), or two
# logits, not relevant and relevant. The names are those of ``ModelProfile.logits``.
LOGIT_LAYOUTS: dict[tuple[int, ...], str] = {(): "single", (1,): "single", (2,): "pair"}
# The column of a row of logits that holds the score: the only one, or the "relevant" one of two
SCORE_COLUMNS = {"single": 0, "pair": 1}


def logits_layout(model: str, shape: tuple[int, ...]) -> str:
    """The layout (``single`` or ``pair``) of the output of ``model``, whose engine gave ``shape``
    for a batch of one pair.

    Raises ``TensorRTStartupError`` for any other shape, and for a model that the table of supported
    models lists with another layout than the one its engine gives: a score read from the wrong
    column would not fail, it would put the pairs in the wrong order.
    """
    layout = LOGIT_LAYOUTS.get(shape[1:])
    if layout is None:
        raise TensorRTStartupError(
            "model-unavailable",
            f"RERANKING_MODEL={model!r} gives an output of shape {shape} for one pair. A reranker "
            "reads one score (shape (1, 1)) or two logits, not relevant and relevant "
            "(shape (1, 2)); this model is not a cross-encoder with a classification head.",
        )
    listed = SUPPORTED_MODELS.get(model)
    if listed is not None and listed.logits != layout:
        raise TensorRTStartupError(
            "model-unavailable",
            f"RERANKING_MODEL={model!r} is declared with the {listed.logits!r} logits layout, but "
            f"its engine gives an output of shape {shape} for one pair, which is the {layout!r} "
            "layout. Correct the entry of the model in supported_models.py, or choose another "
            "model.",
        )
    return layout


def _query_end(encoding: Encoding) -> int:
    """The position in the query where the last of its tokens in ``encoding`` ends (0 when the
    window left none)."""
    return max((encoding.offsets[index][1] for index, side in enumerate(encoding.sequence_ids) if side == 0), default=0)


class TensorRTRerankAdapter:
    """Score (query, document) pairs with a cross-encoder running on TensorRT."""

    def __init__(
        self,
        model: str | None = None,
        workers: int | None = None,
        tf32: bool | None = None,
        model_dir: str | None = None,
        cache_dir: str | None = None,
        max_batch: int | None = None,
    ) -> None:
        started = time.perf_counter()
        self.metrics: Metrics = NO_METRICS  # set before the engine runs, so that the warm-up is not counted; see report_to
        model = model or settings.RERANKING_MODEL
        self.workers = workers or settings.RERANKING_WORKERS
        self.tf32 = settings.RERANKING_TF32 if tf32 is None else tf32
        self.max_batch = max_batch or settings.reranking_max_batch
        # Made before the engine, so that nothing which can fail stands between the engine and the ``try`` below.
        self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="tensorrt-rerank")
        gpu = probe_gpu()
        files = fetch_model(model, model_dir or settings.RERANKING_MODEL_DIR, "RERANKING_MODEL")
        self._tokenizer, self._pad_id = load_tokenizer(files.tokenizer, truncation_strategy="only_first")
        self._whole_pair_tokenizer, _ = load_tokenizer(files.tokenizer)  # cuts the longer side: for a memory over the window
        self._counter = counting_tokenizer(self._tokenizer)
        # What the model's own tokenizer adds around a pair: 3 for BERT ([CLS] [SEP] [SEP]), 4 for XLM-RoBERTa (<s> </s></s> </s>)
        self.pair_special_tokens: int = self._tokenizer.num_special_tokens_to_add(is_pair=True)
        # The most tokens of a pair it reads: what its engine is built for and its tokenizer cuts to
        self.window: int = MAX_SEQUENCE
        opened = open_engine(
            onnx_path=files.onnx,
            model_sha256=files.onnx_sha256,
            data_sha256=files.onnx_data_sha256,
            group_name=model_slug(model, "RERANKING_MODEL"),
            cache_dir=Path(cache_dir or settings.RERANKING_ENGINE_CACHE_DIR),
            gpu=gpu,
            tf32=self.tf32,
            profile=engine_profile(self.max_batch, typical=TYPICAL_SHAPE),
            contexts=self.workers,
        )
        self._engine = opened.engine
        try:
            self.logits: str = self._read_logits(model, listed=model in SUPPORTED_MODELS)
            self.score("warm-up query", ["warm-up document"])
            self.startup = StartupReport(
                role="reranker",
                seconds=time.perf_counter() - started,
                cache_hit=opened.cache_hit,
                reason=opened.reason,
                engine_dir=opened.directory,
                gpu=gpu,
                tf32=self.tf32,
                workers=self.workers,
                max_batch=self.max_batch,
                cuda_context=cuda_context_handle(),
                memory=gpu_memory(),
            )
            logger.info(self.startup.summary())
        except BaseException:
            # A refused start must not keep the engine and its device buffers in GPU memory; the error that refused it surfaces.
            self.close()
            raise

    def report_to(self, metrics: Metrics) -> None:
        """Report the time of every batch the engine runs from now on to ``metrics``."""
        self.metrics = metrics

    def _read_logits(self, model: str, *, listed: bool) -> str:
        """The layout of the output of the engine, read from what it gives for one pair; a model
        with two logits is logged, as its score is not the first one."""
        shape = self._run(self._encode([("warm-up query", "warm-up document")])).shape
        layout = logits_layout(model, shape)
        if layout == "pair":
            source = "declared by its profile" if listed else "read from its engine"
            logger.info(
                "%s gives two logits a pair, not relevant and relevant (%s): "
                "the score is the second one", model, source,
            )
        return layout

    def count_tokens(self, texts: list[str]) -> list[int]:
        """The tokens of each text in full (the engine reads at most 512 of a pair), without the
        special tokens, counted with the reranker's own tokenizer."""
        return [len(encoding.ids) for encoding in self._counter.encode_batch(texts, add_special_tokens=False)]

    def query_read(self, query: str, documents: list[str]) -> list[str]:
        """The start of ``query`` that each pair keeps: the text up to the end of the last query
        token the window leaves, since the query side gives way (all of the query when it fits)."""
        return [query[:_query_end(encoding)] for encoding in self._encode([(query, document) for document in documents])]

    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        """Score documents by relevance to query, best first."""
        if not documents:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._rerank_sync, query, documents)

    def _rerank_sync(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        scores = self.score(query, documents)
        return sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)

    def score(self, query: str, documents: list[str]) -> list[float]:
        """The raw relevance logit of each document, in input order: the score of a model with one
        logit, the "relevant" one of a model with two."""
        chunks = [
            self._score_chunk(query, documents[start:start + self.max_batch])
            for start in range(0, len(documents), self.max_batch)
        ]
        scores = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        self._engine.verify()
        ensure_finite(scores, "reranker", "scores")
        return scores.tolist()

    def _score_chunk(self, query: str, documents: list[str]) -> np.ndarray:
        started = time.perf_counter()
        encodings = self._encode([(query, document) for document in documents])
        logits = self._run(encodings).reshape(len(encodings), -1)
        scores = logits[:, SCORE_COLUMNS[self.logits]].astype(np.float32)
        self.metrics.rerank_batch(time.perf_counter() - started)
        return scores

    def _run(self, encodings: list[Encoding]) -> np.ndarray:
        """What the engine outputs for these pairs, padded to the longest, as it gives it."""
        features = pad_batch(encodings, self._pad_id, MIN_SEQUENCE)
        inputs = {name: features[name] for name in self._engine.input_names if name in features}
        return self._engine.infer(inputs)

    def _encode(self, pairs: list[tuple[str, str]]) -> list[Encoding]:
        """Each pair as token ids, the query side cut to fit and the memory side whole."""
        try:
            return self._tokenizer.encode_batch(pairs)
        except Exception as exc:  # tokenizers raises a bare Exception, told apart by its text
            if not str(exc).startswith(_TRUNCATION_REFUSAL):
                raise
            return [self._encode_pair(query, document) for query, document in pairs]

    def _encode_pair(self, query: str, document: str) -> Encoding:
        try:
            return self._tokenizer.encode(query, document)
        except Exception:  # noqa: BLE001 - only called once the batch was refused for truncation: the pairs are strings
            return self._whole_pair_tokenizer.encode(query, document)  # a memory over the window: the old cut

    def unusable_reason(self) -> str:
        """Why this reranker can serve no more (an engine that met a sticky CUDA error), or an empty string."""
        failure = self._engine.failure
        return f"the reranker engine is unusable after an earlier failure ({failure}); restart the server" if failure else ""

    def close(self) -> None:
        """Wait for running jobs, then release the engine and its device memory (even when the wait fails)."""
        try:
            self._executor.shutdown(wait=True)
        finally:
            self._engine.close()
