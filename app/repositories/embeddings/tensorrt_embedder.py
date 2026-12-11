# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Embeddings computed in this process by a BERT-style model on TensorRT (strict fp32, NVIDIA GPU).

This is the default embeddings provider (``EMBEDDING_PROVIDER=TensorRT``). Construction is the
start-up warm-up: it probes the GPU, fetches the model once, reads the model's profile from its
own files (see ``model_profile``), builds or loads the engine for the current fingerprint, embeds
one text, checks that the vector is as wide as ``EMBEDDING_DIMENSIONS`` can be for this model, logs
how long that took, why the engine was built or reused and the whole profile, and raises
``TensorRTStartupError`` when any step fails. There is no CPU path and nothing falls back to
another provider.

A text becomes one vector the way the model's profile defines it: the tokenizer adds the special
tokens and truncates to the model's window (512 tokens for the bge models), the profile's pooling
turns the token vectors into one (the hidden state at ``[CLS]`` for the bge models, the mean over
the attention mask for the e5 and nomic models, both computed in float64), and the vector is scaled
to length 1 (L2 normalisation) when the model's pipeline does, so the dot product of two vectors is
their cosine similarity. A search query is written after the profile's query prefix and a stored
text after its document prefix (both empty for the bge models). A model that supports it may give a
narrower vector (Matryoshka): the vector is cut to ``EMBEDDING_DIMENSIONS`` and scaled to length 1
again, after the layer norm that the model's card asks for, if it does.
``count_tokens`` counts a text with the same tokenizer and no truncation, which is how the server
knows that a memory does not fit the window the model reads (see ``app.utils.token_window``).

The engine is built for batches of 1 to ``EMBEDDING_MAX_BATCH`` texts (default 8) and sequences of 2
to the window. A batch is padded to its longest text, and never to fewer than two tokens; more texts
than the largest batch are embedded in chunks of that size. The largest batch sets the GPU memory
the engine reserves, and it is part of the engine's cache fingerprint. The engine has one execution
context, so calls run one at a time on one worker thread and never block the event loop.
"""
from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from app.config.settings import settings
from app.exceptions import TensorRTStartupError
from app.protocols.embedding_protocol import EmbeddingsAdapter
from app.protocols.metrics_protocol import NO_METRICS, Metrics
from app.repositories.embeddings.model_profile import (
    DEFAULT_INPUT_NAMES,
    ModelProfile,
    ResolvedProfile,
    refusal,
    resolve_embedder_profile,
    with_engine,
    with_files,
)
from app.repositories.embeddings.supported_models import SUPPORTED_MODELS
from app.repositories.embeddings.tensorrt_cache import open_engine
from app.repositories.embeddings.tensorrt_common import (
    MIN_SEQUENCE,
    StartupReport,
    engine_profile,
    ensure_finite,
    layer_norm,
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

TYPICAL_SHAPE = (16, 128)  # texts by tokens the engine is tuned for (the batch is capped at the largest batch)
WARM_UP_TEXT = "warm-up"
HIDDEN_STATE_DIMENSIONS = 3  # batch, tokens, width
# The outputs a model puts its hidden state of each token in, the first it has being the one read
TOKEN_OUTPUTS = ("last_hidden_state", "token_embeddings")


class TensorRTEmbeddingsAdapter(EmbeddingsAdapter):
    """Embed texts with a BERT-style model (bge, e5, nomic, ...) running on TensorRT."""

    def __init__(
        self,
        model: str | None = None,
        tf32: bool | None = None,
        model_dir: str | None = None,
        cache_dir: str | None = None,
        dimensions: int | None = None,
        max_batch: int | None = None,
    ) -> None:
        started = time.perf_counter()
        self.metrics: Metrics = NO_METRICS  # set before the engine runs, so that the warm-up is not counted; see report_to
        self.model = model or settings.EMBEDDING_MODEL
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS
        self.tf32 = settings.EMBEDDING_TF32 if tf32 is None else tf32
        self.workers = 1
        self.max_batch = max_batch or settings.EMBEDDING_MAX_BATCH
        # Made before the engine, so that nothing which can fail stands between the engine and the ``try`` below.
        self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="tensorrt-embed")
        gpu = probe_gpu()
        files = fetch_model(self.model, model_dir or settings.EMBEDDING_MODEL_DIR, "EMBEDDING_MODEL")
        resolved = resolve_embedder_profile(
            files.directory,
            self.model,
            SUPPORTED_MODELS.get(self.model),
            pooling=settings.EMBEDDING_POOLING,
            query_prefix=settings.EMBEDDING_QUERY_PREFIX,
            document_prefix=settings.EMBEDDING_DOCUMENT_PREFIX,
            window_cap=settings.MODEL_WINDOW_CAP,
        )
        resolved = with_files(resolved, external_data=files.onnx_data is not None)
        self.profile: ModelProfile = resolved.profile
        self._tokenizer, self._pad_id = load_tokenizer(files.tokenizer)
        self._tokenizer.enable_truncation(max_length=self.profile.window)  # the model's window
        self._counter = counting_tokenizer(self._tokenizer)
        opened = open_engine(
            onnx_path=files.onnx,
            model_sha256=files.onnx_sha256,
            data_sha256=files.onnx_data_sha256,
            group_name=model_slug(self.model, "EMBEDDING_MODEL"),
            cache_dir=Path(cache_dir or settings.EMBEDDING_ENGINE_CACHE_DIR),
            gpu=gpu,
            tf32=self.tf32,
            profile=engine_profile(
                self.max_batch, typical=TYPICAL_SHAPE, window=self.profile.window,
            ),
            contexts=self.workers,
        )
        self._engine = opened.engine
        try:
            resolved = self._warm_up(resolved)
            self.profile = resolved.profile
            self.startup = StartupReport(
                role="embedder",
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
            logger.info(f"embedder profile of {resolved.describe()}; vectors of {self.dimensions}")
        except BaseException:
            self.close()  # a refused start must not keep the engine in GPU memory; the error that refused it surfaces
            raise

    def report_to(self, metrics: Metrics) -> None:
        """Report the time of every batch the engine runs from now on to ``metrics``."""
        self.metrics = metrics

    def _warm_up(self, resolved: ResolvedProfile) -> ResolvedProfile:
        """Run the engine once, refuse what it cannot serve, return the profile with its answers.

        The inputs the engine takes and the width of the model's vector are read from the engine
        itself, and the width is checked against ``EMBEDDING_DIMENSIONS`` before any vector is used.
        """
        self._input_names = tuple(self._engine.input_names)
        self._check_inputs()
        self._engine.use_output(self._token_output())
        hidden, _ = self._encode([WARM_UP_TEXT])
        native = self._native_width(hidden)
        self._check_width(native)
        self.embed([WARM_UP_TEXT])  # the whole path, which refuses a vector that is not finite
        return with_engine(resolved, input_names=self._input_names, native_dims=native)

    def _token_output(self) -> str:
        """The output that holds the hidden state of each token, which the embedder pools itself.

        A model that gives it beside a vector of its own (``sentence_embedding``) names it
        ``last_hidden_state`` or ``token_embeddings``; the others are computed and ignored. A model
        with one output is read as it is, as it always was.
        """
        names = self._engine.output_names
        if len(names) == 1:
            return str(names[0])
        found = [name for name in TOKEN_OUTPUTS if name in names]
        if not found:
            raise refusal(
                f"{self.model} has the outputs {', '.join(names)}, and the embedder reads the "
                f"hidden state of each token from the one called {' or '.join(TOKEN_OUTPUTS)}",
            )
        return found[0]

    def _check_inputs(self) -> None:
        """Refuse an engine that reads inputs the embedder does not feed (``position_ids``, say)."""
        names = self._input_names
        if "input_ids" not in names or any(name not in DEFAULT_INPUT_NAMES for name in names):
            raise refusal(
                f"{self.model} takes the inputs {', '.join(names) or 'none'}, and the embedder "
                f"feeds {', '.join(DEFAULT_INPUT_NAMES)} (token_type_ids only if the model has it)",
            )

    def _native_width(self, hidden: np.ndarray) -> int:
        """The width of the model's vector: its output is one hidden state per token."""
        if hidden.ndim != HIDDEN_STATE_DIMENSIONS:
            raise refusal(
                f"{self.model} outputs {hidden.ndim} dimensions, and the embedder pools a hidden "
                "state of three (batch, tokens, width); a model that is pooled already is no use",
            )
        width: int = hidden.shape[2]
        return width

    def _check_width(self, native: int) -> None:
        """Refuse an ``EMBEDDING_DIMENSIONS`` the model cannot give (its width or a cut of it)."""
        wanted = self.dimensions
        cuts = [dims for dims in self.profile.matryoshka_dims if dims < native]
        if wanted in cuts:
            return
        if cuts and wanted < native:
            raise TensorRTStartupError(
                "dimensions",
                f"{self.model} produces {native}-dimensional embeddings and can be cut to "
                f"{', '.join(map(str, cuts))} only, but EMBEDDING_DIMENSIONS is {wanted}. "
                f"Set EMBEDDING_DIMENSIONS to {native} or one of those; memories already stored "
                "need `--re-embed` after a change (see docs/embedding_migration.md).",
            )
        if wanted != native:
            raise TensorRTStartupError(
                "dimensions",
                f"{self.model} produces {native}-dimensional embeddings but EMBEDDING_DIMENSIONS is "
                f"{wanted}. Set EMBEDDING_DIMENSIONS={native}, or choose a model that produces "
                f"{wanted}; memories already stored need `--re-embed` after a change "
                "(see docs/embedding_migration.md).",
            )

    async def generate_embedding(self, text: str) -> list[float]:
        return (await self.generate_embeddings([text]))[0]

    async def embed_query(self, text: str) -> list[float]:
        """The vector of a search query: the text after the profile's query prefix."""
        return (await self._embed_apart([text], self.profile.query_prefix))[0]

    async def generate_embeddings(self, texts: list[str]) -> list[list[float]]:
        """One vector per stored text, in order, each after the profile's document prefix.

        An empty list yields an empty list.
        """
        return await self._embed_apart(texts, self.profile.document_prefix)

    async def _embed_apart(self, texts: list[str], prefix: str) -> list[list[float]]:
        """``embed`` on the worker thread (never on the event loop), after ``prefix``.

        The texts are checked first, so that an empty text stays refused whatever the prefix
        makes of it.
        """
        self._require_text(texts)
        written = [prefix + text for text in texts]
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.embed, written)

    @property
    def text_special_tokens(self) -> int:
        """What the model's own tokenizer adds around one text: 2 for BERT ([CLS] [SEP]), which its window of 512 has to hold too."""
        return int(self._tokenizer.num_special_tokens_to_add(is_pair=False))

    def count_tokens(self, texts: list[str]) -> list[int]:
        """The tokens of each text in full (the engine reads at most 512 of them), without
        ``[CLS]`` and ``[SEP]``."""
        return [len(encoding.ids) for encoding in self._counter.encode_batch(texts, add_special_tokens=False)]

    @staticmethod
    def _require_text(texts: list[str]) -> None:
        """Refuse a text the model cannot embed, naming its position, before any GPU work is done."""
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"cannot embed {type(text).__name__} (text {index} of {len(texts)} is not a string)")
            if not text.strip():
                raise ValueError(f"cannot embed empty text (text {index} of {len(texts)} is empty or only whitespace)")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` as they are (no prefix) on the calling thread, a batch at a time."""
        if not texts:
            return []
        self._require_text(texts)
        chunks = [
            self._embed_chunk(texts[start:start + self.max_batch])
            for start in range(0, len(texts), self.max_batch)
        ]
        vectors = np.concatenate(chunks)
        self._engine.verify()
        ensure_finite(vectors, "embedder", "embeddings")
        embeddings: list[list[float]] = vectors.tolist()  # numpy types tolist() as Any
        return embeddings

    def _embed_chunk(self, texts: list[str]) -> np.ndarray:
        started = time.perf_counter()
        hidden, mask = self._encode(texts)
        vectors = self._finish(self._pool(hidden, mask))
        self.metrics.embed_batch(time.perf_counter() - started)
        return vectors

    def _encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """The engine's hidden states for ``texts`` (batch, tokens, width), and their mask."""
        encodings = self._tokenizer.encode_batch(texts)
        features = pad_batch(encodings, self._pad_id, MIN_SEQUENCE)
        hidden = self._engine.infer({name: features[name] for name in self._input_names})
        return hidden, features["attention_mask"]

    def _pool(self, hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """One float64 vector per text: its ``[CLS]`` state, or the mean of its tokens' states."""
        if self.profile.pooling == "cls":
            return hidden[:, 0, :].astype(np.float64)
        weights = mask[:, :, np.newaxis]  # 1 for a token, 0 for the padding of a batch, which weighs nothing
        total: np.ndarray = (hidden * weights).sum(axis=1)  # float32 states times int64 weights are float64
        mean: np.ndarray = total / weights.sum(axis=1)  # a text always has tokens: [CLS] and [SEP] at least
        return mean

    def _finish(self, pooled: np.ndarray) -> np.ndarray:
        """The model's vector from the pooled one.

        A narrower ``EMBEDDING_DIMENSIONS`` cuts it (after the layer norm of a model that asks for
        one); it then has length 1 again, as it has when the model's pipeline normalises.
        """
        cut = self.dimensions < pooled.shape[1]
        if cut and self.profile.truncation_layer_norm:
            pooled = layer_norm(pooled)
        if cut:
            pooled = pooled[:, :self.dimensions]
        if not (cut or self.profile.normalize):
            return pooled
        with np.errstate(all="ignore"):  # a zero vector divides to NaN, which embed() refuses
            normalised: np.ndarray = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return normalised

    def unusable_reason(self) -> str:
        """Why this embedder can serve no more (an engine that met a sticky CUDA error), or an empty string."""
        failure = self._engine.failure
        return f"the embedder engine is unusable after an earlier failure ({failure}); restart the server" if failure else ""

    def close(self) -> None:
        """Wait for running jobs, then release the engine and its device memory (even when the wait fails)."""
        try:
            self._executor.shutdown(wait=True)
        finally:
            self._engine.close()
