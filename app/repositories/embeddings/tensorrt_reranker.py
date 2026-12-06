# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Cross-encoder reranker that runs the model directly on TensorRT (strict fp32, NVIDIA GPU only).

Construction is the start-up warm-up: it probes the GPU, fetches the model once, builds or loads
the engine for the current fingerprint, scores one pair, logs how long that took and why the
engine was built or reused, and raises ``TensorRTStartupError`` when any step fails. Nothing
falls back to another device or provider.

The engine is built for batches of 1 to ``RERANKING_MAX_BATCH`` pairs, which follows
``DENSE_SEARCH_CANDIDATES`` (default 20) unless it is set, and sequences of 2 to 512 tokens. Larger
requests are split into chunks of the largest batch; a batch is padded to its longest pair, and never
to fewer than two tokens, so no call falls outside that profile. The largest batch sets the GPU memory
the engine reserves, and it is part of the engine's cache fingerprint.
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.config.settings import settings
from app.repositories.embeddings.tensorrt_cache import open_engine
from app.repositories.embeddings.tensorrt_common import (
    MIN_SEQUENCE,
    StartupReport,
    engine_profile,
    ensure_finite,
    pad_batch,
)
from app.repositories.embeddings.tensorrt_model import (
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
        model = model or settings.RERANKING_MODEL
        self.workers = workers or settings.RERANKING_WORKERS
        self.tf32 = settings.RERANKING_TF32 if tf32 is None else tf32
        self.max_batch = max_batch or settings.reranking_max_batch
        # Made before the engine, so that nothing which can fail stands between the engine and the ``try`` below.
        self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="tensorrt-rerank")
        gpu = probe_gpu()
        files = fetch_model(model, model_dir or settings.RERANKING_MODEL_DIR, "RERANKING_MODEL")
        self._tokenizer, self._pad_id = load_tokenizer(files.tokenizer)
        opened = open_engine(
            onnx_path=files.onnx,
            model_sha256=files.onnx_sha256,
            group_name=model_slug(model, "RERANKING_MODEL"),
            cache_dir=Path(cache_dir or settings.RERANKING_ENGINE_CACHE_DIR),
            gpu=gpu,
            tf32=self.tf32,
            profile=engine_profile(self.max_batch, typical=TYPICAL_SHAPE),
            contexts=self.workers,
        )
        self._engine = opened.engine
        try:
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
        """The raw relevance logit of each document, in input order."""
        chunks = [
            self._score_chunk(query, documents[start:start + self.max_batch])
            for start in range(0, len(documents), self.max_batch)
        ]
        scores = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        self._engine.verify()
        ensure_finite(scores, "reranker", "scores")
        return scores.tolist()

    def _score_chunk(self, query: str, documents: list[str]) -> np.ndarray:
        encodings = self._tokenizer.encode_batch([(query, document) for document in documents])
        features = pad_batch(encodings, self._pad_id, MIN_SEQUENCE)
        logits = self._engine.infer({name: features[name] for name in self._engine.input_names if name in features})
        return logits.reshape(len(encodings), -1)[:, 0].astype(np.float32)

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
