# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The TensorRT reranker adapter on the real GPU: scores, ordering, batching, concurrency, failures.

The model is the real cross-encoder, run in strict fp32 by TensorRT. The golden scores were
generated once on the development GPU (RTX PRO 4000 Blackwell, TensorRT 11.4, strict fp32); a CPU
fp32 reference agrees with them to about 1e-5, so the tolerance is small but not bit-exact.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from cuda.bindings import runtime as cudart
from pydantic import ValidationError

from app.bootstrap import operator_failure
from app.config.settings import Settings, settings
from app.exceptions import (
    EmbeddingUnavailableError,
    ModelUnavailableError,
    TensorRTError,
    TensorRTUnavailableError,
)
from app.repositories.embeddings import tensorrt_reranker as tensorrt_reranker_module
from app.repositories.embeddings.tensorrt_common import engine_profile, ensure_finite
from app.repositories.embeddings.tensorrt_reranker import (
    TYPICAL_SHAPE,
    TensorRTRerankAdapter,
)
from app.repositories.embeddings.tensorrt_runtime import (
    OptimizationProfile,
    process_gpu_bytes,
)
from app.utils.embedding_helpers import build_memory_text
from tests.token_limit_support import TokenizerCounter, memory_with_tokens

TOLERANCE = 2e-3
MAX_BATCH = 20  # the largest batch of the session reranker: the candidates of a search (DENSE_SEARCH_CANDIDATES)

GOLDEN = [
    ("how many people live in berlin",
     "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometres.",
     9.2594),
    ("how many people live in berlin", "Berlin is well known for its museums and its nightlife.", -2.8715),
    ("what is the capital of france", "Paris is the capital and most populous city of France.", 8.3252),
    ("what is the capital of france", "The Rhone flows from Switzerland through France to the Mediterranean.", -9.5446),
    ("python list comprehension",
     "A list comprehension builds a list from an iterable in a single expression.", 4.3268),
    ("python list comprehension", "Pythons are large non-venomous snakes found in Africa and Asia.", -4.5927),
    ("redis", "Redis is an in-memory data store used for caching.", 9.0325),
    ("", "", 8.1541),
]

QUERY = "which database is good for caching"
DOCUMENTS = [
    "Redis is an in-memory data store used for caching and session storage.",
    "PostgreSQL is a relational database with ACID transactions.",
    "Memcached is a distributed memory caching system.",
    "Rust offers memory safety without garbage collection.",
    "A cache stores copies of data so that later requests are served faster.",
    "SQLite is an embedded SQL database engine.",
    "Bananas are rich in potassium.",
    "The query planner chooses between index scans and sequential scans.",
]


@pytest.fixture(scope="module")
def baseline(tensorrt_reranker):
    return np.array(tensorrt_reranker.score(QUERY, DOCUMENTS))


@pytest.mark.parametrize(("query", "document", "expected"), GOLDEN)
def test_scores_match_the_golden_values(tensorrt_reranker, query, document, expected):
    [score] = tensorrt_reranker.score(query, [document])

    assert score == pytest.approx(expected, abs=TOLERANCE)


def test_scores_do_not_depend_on_how_pairs_are_batched(tensorrt_reranker, baseline):
    one_by_one = [tensorrt_reranker.score(QUERY, [document])[0] for document in DOCUMENTS]

    assert one_by_one == pytest.approx(baseline, abs=1e-3)


async def test_rerank_returns_indexes_and_scores_best_first(tensorrt_reranker, baseline):
    ranked = await tensorrt_reranker.rerank(QUERY, DOCUMENTS)

    assert [index for index, _ in ranked] == list(np.argsort(-baseline, kind="stable"))
    assert [score for _, score in ranked] == pytest.approx(sorted(baseline, reverse=True), abs=1e-3)
    assert ranked[0][0] == 0
    assert all(isinstance(index, int) and isinstance(score, float) for index, score in ranked)


async def test_equal_scores_keep_the_input_order(tensorrt_reranker):
    ranked = await tensorrt_reranker.rerank("redis", ["same text"] * 4)

    assert [index for index, _ in ranked] == [0, 1, 2, 3]


async def test_no_documents_return_nothing_without_running_the_model(tensorrt_reranker):
    assert await tensorrt_reranker.rerank("anything", []) == []
    assert tensorrt_reranker.score("anything", []) == []


@pytest.mark.parametrize("count", [MAX_BATCH - 1, MAX_BATCH, MAX_BATCH + 1, 2 * MAX_BATCH + 5])
def test_batches_beyond_the_profile_are_split_into_chunks(tensorrt_reranker, count):
    documents = [f"{DOCUMENTS[index % len(DOCUMENTS)]} number {index}" for index in range(count)]

    together = tensorrt_reranker.score(QUERY, documents)
    separately = [score for start in range(0, count, 20) for score in tensorrt_reranker.score(QUERY, documents[start:start + 20])]

    assert len(together) == count
    assert together == pytest.approx(separately, abs=1e-3)


def test_a_pair_longer_than_512_tokens_is_truncated(tensorrt_reranker):
    long_document = "database caching " * 600

    [truncated] = tensorrt_reranker.score(QUERY, [long_document])
    [longer] = tensorrt_reranker.score(QUERY, [long_document + "bananas and potassium " * 200])

    assert np.isfinite(truncated)
    assert longer == pytest.approx(truncated, abs=1e-4)  # everything past 512 tokens is ignored


def test_a_pair_over_the_window_is_cut_on_the_query_side_and_the_memory_is_read_whole(tensorrt_reranker):
    counter = TokenizerCounter(tensorrt_reranker._tokenizer)
    document = build_memory_text(memory_with_tokens(counter, 445, tags=["t"]))  # the largest memory the server accepts
    answering_tail = build_memory_text(memory_with_tokens(counter, 445, tags=["the cache runs on host db2"]))
    query = "which host runs the cache? " + "and why did the deploy fail " * 20
    longer_query = query + "bananas and potassium " * 50

    [first], [second], [other] = (
        tensorrt_reranker.score(query, [document]),
        tensorrt_reranker.score(longer_query, [document]),
        tensorrt_reranker.score(query, [answering_tail]),
    )

    assert second == pytest.approx(first, abs=1e-4)  # past its 64 tokens of room the query is ignored
    assert abs(other - first) > 0.05  # while the last words of the memory, which answer it, are read


def test_a_memory_over_the_window_in_a_batch_leaves_the_other_pairs_cut_on_the_query_side_only(tensorrt_reranker):
    counter = TokenizerCounter(tensorrt_reranker._tokenizer)
    legacy = build_memory_text(memory_with_tokens(counter, 560))  # stored before the size limit existed
    normal = build_memory_text(memory_with_tokens(counter, 445))
    query = "which host runs the cache and why did the deploy fail " * 20

    [_, together] = tensorrt_reranker.score(query, [legacy, normal])
    [alone] = tensorrt_reranker.score(query, [normal])

    assert together == pytest.approx(alone, abs=1e-3)


def test_the_reranker_says_how_much_of_the_query_each_pair_keeps(tensorrt_reranker):
    counter = TokenizerCounter(tensorrt_reranker._tokenizer)
    largest = build_memory_text(memory_with_tokens(counter, 445))
    medium = build_memory_text(memory_with_tokens(counter, 200))
    query = "which host runs the cache? " + "and why did the deploy fail " * 20  # about 130 tokens
    longer = query * 8

    [query_tokens] = counter.count_tokens([query])
    reads = tensorrt_reranker.query_read(query, [largest, medium, "a short note"])
    long_reads = tensorrt_reranker.query_read(longer, [largest, medium])

    assert reads[1:] == [query.rstrip(), query.rstrip()]  # a query that fits is kept whole (up to its last token)
    assert counter.count_tokens(reads) == [64, query_tokens, query_tokens]  # beside the largest memory the query keeps 512 - 3 - 445
    assert all(longer.startswith(read) for read in long_reads)  # what is kept is the start of the query
    assert counter.count_tokens(long_reads) == [64, 512 - 3 - 200]
    assert tensorrt_reranker.query_read(query, []) == []


def test_a_query_that_has_no_tokens_keeps_nothing(tensorrt_reranker):
    assert tensorrt_reranker.query_read("   ", ["a short note", "another one"]) == ["", ""]
    assert tensorrt_reranker.query_read("", ["a short note"]) == [""]


def test_the_reading_of_a_memory_over_the_window_is_a_count_not_a_failure(tensorrt_reranker):
    counter = TokenizerCounter(tensorrt_reranker._tokenizer)
    legacy = build_memory_text(memory_with_tokens(counter, 560))

    [read] = tensorrt_reranker.query_read("which host runs the cache", [legacy])

    assert 0 < counter.count_tokens([read])[0] <= 6  # the pair is cut the old way, longest side first: nothing of the short query is lost


def test_the_reranker_counts_a_text_with_its_own_tokenizer_and_knows_the_special_tokens_of_a_pair(tensorrt_reranker):
    pair = tensorrt_reranker._tokenizer.encode("which host runs the cache", "the cache runs on host db2")

    assert tensorrt_reranker.pair_special_tokens == 3  # [CLS] query [SEP] memory [SEP]
    assert tensorrt_reranker.count_tokens(["which host runs the cache", "the cache runs on host db2"]) == [5, 7]
    assert len(pair.ids) == 5 + 7 + tensorrt_reranker.pair_special_tokens
    assert tensorrt_reranker.count_tokens([]) == []
    assert tensorrt_reranker.count_tokens(["word " * 1_000]) == [1_000]  # in full: the engine's window is not the count's


def test_the_shortest_possible_pair_is_padded_into_the_profile(tensorrt_reranker):
    [score] = tensorrt_reranker.score("", [""])

    assert np.isfinite(score)


def test_startup_report_says_what_the_warm_up_did(tensorrt_reranker):
    report = tensorrt_reranker.startup

    assert report.engine_dir.is_dir()
    assert report.cache_hit or report.reason
    assert not report.tf32
    assert report.workers == 1
    assert ("cache hit" in report.summary()) == report.cache_hit


def test_startup_summary_names_the_gpu_precision_and_engine(tensorrt_reranker):
    report = tensorrt_reranker.startup
    summary = report.summary()

    assert "strict fp32" in summary
    assert report.gpu.name in summary
    assert "GiB)" in summary
    assert "TensorRT 11." in summary
    assert str(report.engine_dir) in summary


def test_tf32_engines_are_a_separate_build_that_stays_close_to_fp32(tmp_path, baseline):
    adapter = TensorRTRerankAdapter(tf32=True, cache_dir=str(tmp_path / "engines"))
    try:
        scores = np.array(adapter.score(QUERY, DOCUMENTS))
        assert adapter.tf32
        assert not adapter.startup.cache_hit
        assert "TF32" in adapter.startup.summary()
        assert scores == pytest.approx(baseline, abs=0.1)
    finally:
        adapter.close()


@pytest.fixture(scope="module")
def two_workers(tensorrt_reranker):
    adapter = TensorRTRerankAdapter(workers=2)  # same fingerprint as the session engine: a cache hit
    yield adapter
    adapter.close()


def test_two_workers_load_the_engine_built_for_one(two_workers):
    assert two_workers.startup.cache_hit
    assert two_workers.startup.workers == 2


def test_a_started_adapter_cuts_a_pair_on_the_query_side_and_has_the_tokenizers_it_counts_and_falls_back_with(two_workers):
    assert two_workers._tokenizer.truncation["strategy"] == "only_first"  # the query gives way, the memory is read whole
    assert two_workers._whole_pair_tokenizer.truncation["strategy"] == "longest_first"  # the old cut, for a memory over the window
    assert two_workers._counter.truncation is None  # counting is in full
    assert (two_workers._pad_id, two_workers.pair_special_tokens) == (0, 3)


def test_threads_scoring_at_once_get_their_own_correct_results(two_workers):
    queries = [f"{QUERY} {index}" for index in range(8)]
    expected = [two_workers.score(query, DOCUMENTS) for query in queries]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda query: two_workers.score(query, DOCUMENTS), queries * 6))

    for index, result in enumerate(results):
        assert result == pytest.approx(expected[index % len(queries)], abs=1e-5)


async def test_concurrent_rerank_calls_keep_their_results_apart(two_workers):
    queries = ["redis", "postgres", "bananas", "garbage collection", "index scans", "session storage"]
    expected = [await two_workers.rerank(query, DOCUMENTS) for query in queries]

    results = await asyncio.gather(*(two_workers.rerank(query, DOCUMENTS) for query in queries * 5))

    for index, result in enumerate(results):
        assert [i for i, _ in result] == [i for i, _ in expected[index % len(queries)]]


@pytest.mark.parametrize("cancel_index", [0, 3], ids=["running", "queued"])
async def test_a_cancelled_rerank_does_not_block_later_jobs(two_workers, cancel_index):
    documents = [f"{DOCUMENTS[index % len(DOCUMENTS)]} {index}" for index in range(4 * MAX_BATCH)]  # four passes a job
    expected = await two_workers.rerank(QUERY, documents)
    tasks = [asyncio.create_task(two_workers.rerank(QUERY, documents)) for _ in range(5)]
    await asyncio.sleep(0)

    tasks[cancel_index].cancel()
    results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=30)
    later = await asyncio.wait_for(two_workers.rerank(QUERY, documents), timeout=30)

    assert isinstance(results[cancel_index], asyncio.CancelledError)
    assert all(result == expected for index, result in enumerate(results) if index != cancel_index)
    assert later == expected


async def test_a_failing_job_does_not_block_later_reranks(tensorrt_reranker):
    failing = tensorrt_reranker.rerank(QUERY, [None])  # a document that cannot be tokenized

    results = await asyncio.gather(
        failing, tensorrt_reranker.rerank(QUERY, DOCUMENTS), return_exceptions=True,
    )

    assert isinstance(results[0], TypeError)
    assert results[1][0][0] == 0


async def test_rerank_joins_the_running_loop_instead_of_asking_for_a_default(monkeypatch, tensorrt_reranker):
    def no_default_loop():
        raise AssertionError("rerank must use asyncio.get_running_loop()")

    monkeypatch.setattr(asyncio, "get_event_loop", no_default_loop)

    ranked = await tensorrt_reranker.rerank(QUERY, DOCUMENTS)

    assert ranked[0][0] == 0


async def test_rerank_works_on_a_fresh_loop_in_a_plain_thread(tensorrt_reranker):
    ranked = await asyncio.to_thread(asyncio.run, tensorrt_reranker.rerank(QUERY, DOCUMENTS))

    assert ranked[0][0] == 0


def test_non_finite_scores_are_refused():
    ensure_finite(np.array([1.0, -2.5], dtype=np.float32), "reranker", "scores")

    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(TensorRTError, match="non-finite"):
            ensure_finite(np.array([1.0, bad], dtype=np.float32), "reranker", "scores")


def test_a_cuda_error_makes_the_adapter_refuse_further_work(tensorrt_reranker):
    adapter = TensorRTRerankAdapter()  # a private adapter: this test ruins its engine on purpose
    try:
        assert adapter.score(QUERY, DOCUMENTS)
        cudart.cudaMemcpy(0, 0, 4, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)  # a failing CUDA call

        with pytest.raises(TensorRTError, match="cudaErrorInvalidValue"):
            adapter._engine.verify()  # the guard every score() ends with
        with pytest.raises(TensorRTError, match="unusable after an earlier failure") as refused:
            adapter.score(QUERY, DOCUMENTS)
        # the reranker's engine raises the error the embedder's does: neither is an embeddings provider
        assert isinstance(refused.value, TensorRTUnavailableError)
        assert isinstance(refused.value, ModelUnavailableError)
        assert not isinstance(refused.value, EmbeddingUnavailableError)
        line = operator_failure(refused.value)
        assert line is not None
        assert "embeddings provider" not in line
    finally:
        adapter.close()
        adapter.close()  # closing twice is harmless


def test_a_failed_warm_up_refuses_the_start_and_releases_the_engine(tensorrt_reranker):
    """A CUDA error is pending on this thread, which the guard at the end of the warm-up finds."""
    held = process_gpu_bytes()
    cudart.cudaMemcpy(0, 0, 4, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)  # a failing CUDA call

    with pytest.raises(TensorRTError, match="cudaErrorInvalidValue") as raised:
        TensorRTRerankAdapter()

    assert raised.value is not None  # the traceback keeps the half-built adapter alive, so only close() frees its engine
    assert process_gpu_bytes() == pytest.approx(held, abs=256 * 1024**2)


def test_a_failure_after_the_warm_up_refuses_the_start_and_releases_the_engine(tensorrt_reranker, monkeypatch):
    """The report of the start-up reads the CUDA context and the GPU memory; a failure there leaves no engine behind."""
    held = process_gpu_bytes()

    def nvml_gone():
        raise TensorRTError("CUDA call failed: the device went away")

    monkeypatch.setattr(tensorrt_reranker_module, "gpu_memory", nvml_gone)

    with pytest.raises(TensorRTError, match="the device went away") as raised:
        TensorRTRerankAdapter()

    assert raised.value is not None
    assert process_gpu_bytes() == pytest.approx(held, abs=256 * 1024**2)


def test_reranking_settings_have_strict_fp32_defaults(monkeypatch):
    for name in ("RERANKING_TF32", "RERANKING_WORKERS", "RERANKING_PROVIDER", "RERANKING_MODEL_DIR",
                 "RERANKING_ENGINE_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings(_env_file=None)

    assert defaults.RERANKING_PROVIDER == "TensorRT"
    assert defaults.RERANKING_TF32 is False
    assert defaults.RERANKING_WORKERS == 1
    assert defaults.RERANKING_MODEL_DIR != defaults.RERANKING_ENGINE_CACHE_DIR
    assert not hasattr(defaults, "RERANKING_ONNX_PROVIDERS")
    assert not hasattr(defaults, "RERANKING_THREADS")


def test_tf32_and_directories_are_read_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("RERANKING_TF32", "true")
    monkeypatch.setenv("RERANKING_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("RERANKING_ENGINE_CACHE_DIR", str(tmp_path / "engines"))
    configured = Settings(_env_file=None)

    assert configured.RERANKING_TF32 is True
    assert str(tmp_path / "models") == configured.RERANKING_MODEL_DIR
    assert str(tmp_path / "engines") == configured.RERANKING_ENGINE_CACHE_DIR


def test_the_session_reranker_is_built_for_one_pass_over_the_candidates_of_a_search(tensorrt_reranker):
    assert tensorrt_reranker.max_batch == MAX_BATCH == Settings(_env_file=None).DENSE_SEARCH_CANDIDATES
    assert tensorrt_reranker.startup.max_batch == MAX_BATCH


@pytest.mark.parametrize(("max_batch", "profile"), [
    (20, OptimizationProfile((1, 2), (20, 336), (20, 512))),
    (10, OptimizationProfile((1, 2), (10, 336), (10, 512))),
    (1, OptimizationProfile((1, 2), (1, 336), (1, 512))),
    (64, OptimizationProfile((1, 2), (20, 336), (64, 512))),  # the profile before the batch was a setting
], ids=["candidates", "ten", "one", "sixty-four"])
def test_the_engine_is_built_for_batches_up_to_the_setting_and_sequences_to_512(max_batch, profile):
    assert engine_profile(max_batch, typical=TYPICAL_SHAPE) == profile


def test_the_largest_batch_follows_the_candidates_unless_it_is_set(monkeypatch):
    for name in ("RERANKING_MAX_BATCH", "DENSE_SEARCH_CANDIDATES"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings(_env_file=None)
    assert (defaults.RERANKING_MAX_BATCH, defaults.reranking_max_batch) == (None, 20)

    monkeypatch.setenv("DENSE_SEARCH_CANDIDATES", "50")
    assert Settings(_env_file=None).reranking_max_batch == 50

    monkeypatch.setenv("RERANKING_MAX_BATCH", "10")
    assert Settings(_env_file=None).reranking_max_batch == 10


@pytest.mark.parametrize("candidates", ["0", "-5"])
def test_candidates_that_are_no_batch_leave_a_largest_batch_of_one(monkeypatch, candidates):
    monkeypatch.delenv("RERANKING_MAX_BATCH", raising=False)
    monkeypatch.setenv("DENSE_SEARCH_CANDIDATES", candidates)

    assert Settings(_env_file=None).reranking_max_batch == 1


@pytest.mark.parametrize("value", ["", "  "])
def test_a_blank_largest_batch_means_not_set(monkeypatch, value):
    monkeypatch.setenv("RERANKING_MAX_BATCH", value)

    assert Settings(_env_file=None).RERANKING_MAX_BATCH is None


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "many"])
def test_the_largest_reranking_batch_must_be_a_positive_integer(monkeypatch, value):
    monkeypatch.setenv("RERANKING_MAX_BATCH", value)

    with pytest.raises(ValidationError, match="RERANKING_MAX_BATCH"):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["0", "-1", "1.5"])
def test_rerank_worker_count_rejects_invalid_limits(monkeypatch, value):
    monkeypatch.setenv("RERANKING_WORKERS", value)

    with pytest.raises(ValidationError, match="RERANKING_WORKERS"):
        Settings(_env_file=None)


def test_adapter_defaults_come_from_the_settings(tensorrt_reranker):
    assert tensorrt_reranker.workers == settings.RERANKING_WORKERS
    assert tensorrt_reranker.tf32 == settings.RERANKING_TF32
