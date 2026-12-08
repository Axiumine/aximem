# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The TensorRT reranker on a cross-encoder of another tokenizer family: ``BAAI/bge-reranker-base`` (XLM-RoBERTa).

The default reranker is a BERT model (WordPiece): its pad token is ``[PAD]``, a pair has three special tokens and the model
takes ``token_type_ids``. This one is XLM-RoBERTa (SentencePiece): the pad token is ``<pad>`` (id 1), a pair is
``<s>`` query ``</s></s>`` memory ``</s>`` (four special tokens), the model takes ``input_ids`` and ``attention_mask`` only,
and its tokenizer counts more tokens than the embedder's for the same text. The model and the engine are the real ones, run
in strict fp32 by TensorRT. The golden scores were measured on the development GPU (RTX PRO 4000 Blackwell, TensorRT 11.4,
strict fp32); no CPU reference of this model was at hand, so they pin this build against a numerical change, and the order of
a relevant and an irrelevant pair is what says that the model is read correctly.
"""
from pathlib import Path

import numpy as np
import pytest

from app.config.settings import settings
from app.repositories.embeddings.tensorrt_model import fetch_model, load_tokenizer
from app.repositories.embeddings.tensorrt_reranker import TensorRTRerankAdapter
from app.utils.embedding_helpers import build_memory_text
from tests.token_limit_support import TokenizerCounter, memory_with_tokens

TOLERANCE = 2e-3
QUERY = "what is panda?"
RELEVANT = (
    "The giant panda (Ailuropoda melanoleuca), sometimes called a panda bear or simply panda, "
    "is a bear species endemic to China."
)
GOLDEN = [(QUERY, "hi", -8.1544), (QUERY, RELEVANT, 6.1821)]


def test_the_model_is_read_the_way_its_tokenizer_family_defines_it(xlmr_reranker):
    tokenizer = xlmr_reranker._tokenizer

    assert xlmr_reranker._pad_id == tokenizer.token_to_id("<pad>") == 1
    assert tokenizer.token_to_id("[PAD]") is None  # the BERT name is not what this tokenizer knows
    assert xlmr_reranker.pair_special_tokens == 4
    assert xlmr_reranker.startup.role == "reranker"
    assert "BAAI--bge-reranker-base" in str(xlmr_reranker.startup.engine_dir)
    assert not xlmr_reranker.startup.tf32


def test_the_pad_id_of_the_tokenizer_file_is_found_in_the_model_directory(xlmr_reranker):
    files = fetch_model("BAAI/bge-reranker-base", settings.RERANKING_MODEL_DIR, "RERANKING_MODEL")

    tokenizer, pad_id = load_tokenizer(files.tokenizer)

    assert files.tokenizer == Path(settings.RERANKING_MODEL_DIR) / "BAAI--bge-reranker-base" / "tokenizer.json"
    assert pad_id == 1
    assert tokenizer.padding is None
    assert tokenizer.num_special_tokens_to_add(is_pair=True) == 4


def test_the_engine_takes_only_the_inputs_the_model_declares_and_only_those_are_fed(xlmr_reranker, monkeypatch):
    fed, infer = [], xlmr_reranker._engine.infer

    def recording(arrays):
        fed.append(sorted(arrays))
        return infer(arrays)

    monkeypatch.setattr(xlmr_reranker._engine, "infer", recording)

    xlmr_reranker.score(QUERY, [RELEVANT])

    assert sorted(xlmr_reranker._engine.input_names) == ["attention_mask", "input_ids"]  # no token_type_ids: the model has none
    assert fed == [["attention_mask", "input_ids"]]


@pytest.mark.parametrize(("query", "document", "expected"), GOLDEN)
def test_scores_match_the_golden_values(xlmr_reranker, query, document, expected):
    [score] = xlmr_reranker.score(query, [document])

    assert score == pytest.approx(expected, abs=TOLERANCE)


async def test_a_relevant_pair_is_scored_above_an_irrelevant_one_and_ranked_first(xlmr_reranker):
    documents = ["Paris is the capital of France.", RELEVANT, "Python is a programming language.", "hi"]

    ranked = await xlmr_reranker.rerank(QUERY, documents)

    assert ranked[0][0] == 1
    assert ranked[0][1] > 5
    assert all(score < 0 for _, score in ranked[1:])
    assert all(isinstance(index, int) and isinstance(score, float) for index, score in ranked)


def test_a_batch_is_padded_with_the_pad_token_of_the_model_and_the_padding_is_masked(xlmr_reranker, monkeypatch):
    fed, infer = [], xlmr_reranker._engine.infer

    def recording(arrays):
        fed.append({name: array.copy() for name, array in arrays.items()})
        return infer(arrays)

    monkeypatch.setattr(xlmr_reranker._engine, "infer", recording)
    documents = ["hi", "word " * 40]

    xlmr_reranker.score(QUERY, documents)

    [batch] = fed
    short = np.flatnonzero(batch["attention_mask"][0] == 0)
    assert len(short) > 0  # the short pair was padded to the longer one
    assert set(batch["input_ids"][0, short]) == {1}  # <pad>
    assert set(batch["attention_mask"][1]) == {1}
    assert batch["input_ids"][0, 0] == batch["input_ids"][1, 0] == 0  # <s> opens each pair


def test_a_score_does_not_depend_on_the_pairs_it_is_batched_with(xlmr_reranker):
    long_document = "panda " * 300

    [alone] = xlmr_reranker.score(QUERY, [RELEVANT])
    [first, _] = xlmr_reranker.score(QUERY, [RELEVANT, long_document])

    assert first == pytest.approx(alone, abs=1e-3)  # a pad token that shifted the positions would change it


def test_batches_beyond_the_profile_are_split_into_chunks_that_score_alike(xlmr_reranker):
    documents = [f"{RELEVANT} number {index}" for index in range(45)]

    together = xlmr_reranker.score(QUERY, documents)
    separately = [score for start in range(0, 45, 20) for score in xlmr_reranker.score(QUERY, documents[start:start + 20])]

    assert together == pytest.approx(separately, abs=1e-3)


def test_a_pair_longer_than_512_tokens_is_cut_on_the_query_side_and_the_memory_is_read_whole(xlmr_reranker):
    counter = TokenizerCounter(xlmr_reranker._tokenizer)
    document = build_memory_text(memory_with_tokens(counter, 444))  # the largest memory this model accepts (512 - 64 - 4)
    query = "which host runs the cache? " + "and why did the deploy fail " * 20
    longer_query = query + "bananas and potassium " * 50

    [first], [second] = xlmr_reranker.score(query, [document]), xlmr_reranker.score(longer_query, [document])

    assert second == pytest.approx(first, abs=1e-4)  # past its 64 tokens of room the query is ignored


def test_the_reranker_counts_a_pair_in_its_own_tokens_and_a_memory_alone_counts_as_it_does_in_the_pair(
    xlmr_reranker, tensorrt_embedder,
):
    text = "Limit Boundary k t"
    pair = xlmr_reranker._tokenizer.encode(QUERY, text)

    assert xlmr_reranker.count_tokens([QUERY, text]) == [pair.sequence_ids.count(0), pair.sequence_ids.count(1)]
    assert len(pair.ids) == sum(xlmr_reranker.count_tokens([QUERY, text])) + 4
    assert xlmr_reranker.count_tokens([text]) == [6]
    assert tensorrt_embedder.count_tokens([text]) == [4]  # the two tokenizers do not count alike


def test_the_reranker_says_how_much_of_the_query_each_pair_keeps_in_text_whatever_its_tokenizer_counts(xlmr_reranker):
    counter = TokenizerCounter(xlmr_reranker._tokenizer)
    largest = build_memory_text(memory_with_tokens(counter, 444))
    medium = build_memory_text(memory_with_tokens(counter, 200))
    query = "which host runs the cache? " + "and why did the deploy fail " * 20
    longer = query * 8

    reads = xlmr_reranker.query_read(query, [largest, medium, "a short note"])
    long_reads = xlmr_reranker.query_read(longer, [largest, medium])

    assert reads[1:] == [query, query]  # the trailing space is a token of this tokenizer, so it is kept with the query
    assert counter.count_tokens(long_reads) == [64, 512 - 4 - 200]  # four special tokens beside the memory, not three
    assert all(longer.startswith(read) for read in long_reads)
    assert len(reads[0]) < len(query.rstrip())  # beside the largest memory this query does not fit


def test_a_query_that_the_embedder_cuts_into_more_tokens_than_the_reranker_does_is_read_whole(xlmr_reranker, tensorrt_embedder):
    chinese = "你好世界这是一个测试" * 12

    assert tensorrt_embedder.count_tokens([chinese]) == [120]  # one token a character
    assert xlmr_reranker.count_tokens([chinese]) == [49]
    assert xlmr_reranker.query_read(chinese, ["a short note"]) == [chinese]  # characters, which both can count


def test_a_memory_over_the_window_is_still_scored_the_old_way_instead_of_failing(xlmr_reranker):
    counter = TokenizerCounter(xlmr_reranker._tokenizer)
    legacy = build_memory_text(memory_with_tokens(counter, 560))  # stored before the size limit existed

    [score] = xlmr_reranker.score("which host runs the cache", [legacy])
    [read] = xlmr_reranker.query_read("which host runs the cache", [legacy])

    assert np.isfinite(score)
    assert 0 < counter.count_tokens([read])[0] <= 6


def test_the_adapter_can_be_built_again_from_the_cached_engine(xlmr_reranker):
    adapter = TensorRTRerankAdapter(model="BAAI/bge-reranker-base")
    try:
        assert adapter.startup.cache_hit
        assert (adapter._pad_id, adapter.pair_special_tokens) == (1, 4)
        assert adapter._tokenizer.truncation["strategy"] == "only_first"
        assert adapter._whole_pair_tokenizer.truncation["strategy"] == "longest_first"
        assert adapter._counter.truncation is None
        assert adapter.score(QUERY, [RELEVANT]) == pytest.approx(xlmr_reranker.score(QUERY, [RELEVANT]), abs=1e-5)
    finally:
        adapter.close()
