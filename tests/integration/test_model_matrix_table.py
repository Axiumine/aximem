# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The fixtures of the model matrix, the table of supported models they must agree with, the recorder and the table generator.

These tests need neither the GPU nor a Qdrant node: they read the fixtures that the matrix gate (``tests/models``) holds the
engines to, and check that every model of ``SUPPORTED_MODELS`` has one (the documentation claims no model that the gate does not
run), that each fixture is complete and says what the code resolves for its model, and that the recorder and the generator of the
documentation table do what they say.
"""
import json

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from app.config.settings import Settings
from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.supported_models import SUPPORTED_MODELS, profile_for
from app.repositories.embeddings.tensorrt_model import PINNED_REVISIONS
from scripts import gen_model_table, record_model_fixture
from scripts.model_reference import cut, pick_score, pool, tokenizer_facts
from tests import model_fixtures
from tests.models import support

SLUGS = model_fixtures.slugs()
EMBEDDERS = support.fixture_slugs("embedder")
DEFAULTS = {"BAAI/bge-small-en-v1.5": "embedder", "Xenova/ms-marco-MiniLM-L-12-v2": "reranker"}
# The fields of a line of the table that a fixture is compared with here (the others are read from the files or the engine)
DECLARED = ("pooling", "normalize", "query_prefix", "document_prefix", "matryoshka_dims", "truncation_layer_norm", "logits")


def test_the_two_default_models_are_in_the_matrix():
    kinds = {model_fixtures.load(slug)["repository"]: model_fixtures.load(slug)["kind"] for slug in SLUGS}

    assert {repository: kinds.get(repository) for repository in DEFAULTS} == DEFAULTS
    assert support.DEFAULT_EMBEDDER in SLUGS
    assert support.DEFAULT_RERANKER in SLUGS


def test_every_model_of_the_table_of_supported_models_has_a_fixture_and_every_fixture_names_a_model_that_is_listed():
    repositories = {model_fixtures.load(slug)["repository"] for slug in SLUGS}

    assert set(SUPPORTED_MODELS) <= repositories
    assert repositories <= set(SUPPORTED_MODELS) | set(DEFAULTS)


@pytest.mark.parametrize("slug", SLUGS)
def test_a_fixture_is_complete_named_after_its_model_and_pinned_to_the_revision_the_code_fetches(slug):
    fixture = model_fixtures.load(slug)

    assert model_fixtures.incomplete(fixture) == []
    assert fixture["slug"] == slug == fixture["repository"].replace("/", "--")
    assert fixture["revision"] == PINNED_REVISIONS.get(fixture["repository"], "main")
    assert fixture.get("onnx_repository") == getattr(tensorrt_model, "ONNX_SOURCES", {}).get(fixture["repository"])


@pytest.mark.parametrize("slug", SLUGS)
def test_what_the_table_declares_for_a_model_is_what_its_fixture_says(slug):
    """A line of the table holds what the files of a model do not say; the fixture holds what its files and its card say.

    The window and the width the engine reads are not compared here: the model's own window is capped, and the width is
    read from the engine. The whole resolved profile is compared with the fixture on the GPU (``tests/models``).
    """
    fixture = model_fixtures.load(slug)
    entry = SUPPORTED_MODELS.get(fixture["repository"])
    declared = {} if entry is None else {
        name: getattr(entry, name) for name in DECLARED
        if getattr(entry, name, None) != getattr(profile_for("a/default"), name, None)
    }

    assert support.profile_differences({name: fixture["profile"][name] for name in declared}, entry) == {}


@pytest.mark.parametrize("slug", EMBEDDERS)
def test_the_vectors_of_an_embedder_fixture_are_as_wide_as_its_profile_says_and_the_prefixes_make_the_sides_differ(slug):
    fixture = model_fixtures.load(slug)
    profile = fixture["profile"]
    golden = fixture["golden"]
    differs = [support.cosine(entry["vector"], entry["query_vector"]) < support.COSINE_MIN for entry in golden]

    assert {len(entry[side]) for entry in golden for side in ("vector", "query_vector")} == {profile["native_dims"]}
    assert len(fixture["pairs"]) == 10
    if profile["normalize"]:
        norms = [np.linalg.norm(entry["vector"]) for entry in golden]
        assert norms == pytest.approx([1.0] * len(golden), abs=1e-6)
    if profile["query_prefix"] != profile["document_prefix"]:
        assert sum(differs) >= len(golden) - 1
    else:
        assert not any(differs)


@pytest.mark.parametrize("slug", support.fixture_slugs("reranker"))
def test_a_reranker_fixture_scores_each_relevant_passage_above_its_irrelevant_one_in_the_reference(slug):
    fixture = model_fixtures.load(slug)
    scores = {(entry["query"], entry["passage"]): entry["score"] for entry in fixture["golden"]}

    wrong = [
        pair["query"] for pair in fixture["pairs"]
        if scores[(pair["query"], pair["relevant"])] <= scores[(pair["query"], pair["irrelevant"])]
    ]

    assert wrong == []
    assert len(fixture["pairs"]) >= 5


def test_every_model_is_in_a_pair_and_the_default_pair_comes_first():
    pairs = support.pair_ids()

    assert pairs[0] == (support.DEFAULT_EMBEDDER, support.DEFAULT_RERANKER)
    assert {embedder for embedder, _ in pairs} == set(EMBEDDERS)
    assert {reranker for _, reranker in pairs} == set(support.fixture_slugs("reranker"))
    assert len(pairs) == len(set(pairs)) == len(EMBEDDERS) + len(support.fixture_slugs("reranker")) - 1


# ---- the table generator ----------------------------------------------------------------------------------------------------


def fixture_of(kind, repository, **profile):
    base = {"pooling": "cls", "window": 512, "query_prefix": "", "document_prefix": "", "matryoshka_dims": [],
            "native_dims": 384, "logits": "single"}
    return {"kind": kind, "repository": repository, "profile": base | profile, "expected_limit": 510, "licence": "mit",
            "gpu_memory_mib": 370}


def test_the_table_lists_the_embedders_and_the_rerankers_with_the_numbers_of_their_fixtures():
    fixtures = [
        fixture_of("embedder", "a/e5", pooling="mean", query_prefix="query: ", document_prefix="passage: ", window=256,
                   matryoshka_dims=[256, 128], native_dims=768),
        fixture_of("reranker", "b/rank", logits="pair") | {"licence": "cc-by-nc-4.0", "gpu_memory_mib": 1536, "expected_limit": 444},
    ]

    assert gen_model_table.table(fixtures).splitlines() == [
        "### Embedders",
        "",
        "| Model | Dimensions | Window | Pooling | Query prefix | Document prefix | Size limit | Licence | GPU memory |",
        "|---|---|---|---|---|---|---|---|---|",
        "| `a/e5` | 768 (256, 128 by truncation) | 256 | MEAN | `query: ` | `passage: ` | 510 | MIT | 370 MiB |",
        "",
        "### Rerankers",
        "",
        "| Model | Window | Scores | Size limit | Licence | GPU memory |",
        "|---|---|---|---|---|---|",
        "| `b/rank` | 512 | two logits (the positive class) | 444 | cc-by-nc-4.0 | 1.5 GiB |",
        "",
        gen_model_table.MEMORY_NOTE,
    ]


def test_the_default_models_are_marked_and_come_first(tmp_path):
    for fixture in (
        fixture_of("embedder", "z/last"), fixture_of("embedder", "BAAI/bge-small-en-v1.5"), fixture_of("embedder", "a/first"),
    ):
        (tmp_path / f"{fixture['repository'].replace('/', '--')}.json").write_text(json.dumps(fixture), encoding="utf-8")

    rows = [fixture["repository"] for fixture in gen_model_table.load_fixtures(tmp_path)]

    assert rows == ["BAAI/bge-small-en-v1.5", "a/first", "z/last"]
    assert gen_model_table.name(fixture_of("embedder", "BAAI/bge-small-en-v1.5")) == "`BAAI/bge-small-en-v1.5` (default)"
    assert gen_model_table.name(fixture_of("embedder", "a/first")) == "`a/first`"


def test_the_table_of_the_repository_has_one_row_for_each_fixture(capsys):
    assert gen_model_table.main([]) == 0

    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("| `")]
    expected = [gen_model_table.embedder_row(model_fixtures.load(slug)) for slug in EMBEDDERS] + [
        gen_model_table.reranker_row(model_fixtures.load(slug)) for slug in support.fixture_slugs("reranker")
    ]
    assert sorted(rows) == sorted(expected)  # the generator puts the default models first
    assert rows[0].startswith("| `BAAI/bge-small-en-v1.5` (default)")


def test_a_preview_prints_the_tables_of_the_models_that_have_a_fixture_and_names_the_others(monkeypatch, capsys):
    monkeypatch.setitem(SUPPORTED_MODELS, "x/unproven", profile_for("x/unproven"))

    assert gen_model_table.main(["--preview"]) == 0

    captured = capsys.readouterr()
    assert "x/unproven" not in captured.out
    assert "`BAAI/bge-small-en-v1.5` (default)" in captured.out
    assert captured.out.rstrip().endswith(gen_model_table.MEMORY_NOTE)
    assert "no fixture, so the matrix does not run: " in captured.err
    assert "x/unproven" in captured.err


def test_a_model_of_the_table_of_supported_models_without_a_fixture_ends_the_command_and_prints_no_table(monkeypatch, capsys):
    monkeypatch.setitem(SUPPORTED_MODELS, "x/unproven", profile_for("x/unproven"))

    assert gen_model_table.main([]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no fixture, so the matrix does not run: " in captured.err
    assert "x/unproven" in captured.err


@pytest.mark.parametrize(("mebibytes", "shown"), [(370, "370 MiB"), (1023, "1023 MiB"), (1024, "1.0 GiB"), (1536, "1.5 GiB")])
def test_the_gpu_memory_is_shown_in_mebibytes_below_a_gibibyte(mebibytes, shown):
    assert gen_model_table.memory(mebibytes) == shown


# ---- the recorder -------------------------------------------------------------------------------------------------------


def test_a_fixture_is_written_with_one_line_for_each_entry_and_reads_back_as_it_was():
    fixture = {
        "slug": "a--b", "kind": "embedder", "profile": {"pooling": "cls"},
        "golden": [{"text": "x", "vector": [0.1, 0.2]}, {"text": "y", "vector": [0.3, 0.4]}],
        "pairs": [{"query": "q", "passage": "p"}], "expected_limit": 510,
    }

    written = record_model_fixture.dump(fixture)

    assert json.loads(written) == fixture
    assert written.splitlines() == [
        "{",
        '  "slug": "a--b",',
        '  "kind": "embedder",',
        '  "profile": {"pooling": "cls"},',
        '  "golden": [',
        '    {"text": "x", "vector": [0.1, 0.2]},',
        '    {"text": "y", "vector": [0.3, 0.4]}',
        "  ],",
        '  "pairs": [',
        '    {"query": "q", "passage": "p"}',
        "  ],",
        '  "expected_limit": 510',
        "}",
    ]


def test_a_fixture_is_named_after_its_repository_the_way_the_model_directory_is():
    assert record_model_fixture.slug_of("BAAI/bge-small-en-v1.5") == "BAAI--bge-small-en-v1.5"
    assert record_model_fixture.slug_of("plain") == "plain"


def test_the_limit_of_an_embedder_is_its_window_less_its_special_tokens_and_its_document_prefix(tmp_path):
    vocabulary = {"[UNK]": 0, "query": 1, ":": 2, "passage": 3, "hello": 4, "world": 5}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    facts = {"single_special_tokens": 2, "pair_special_tokens": 3}

    class Profile:
        window = 512
        document_prefix = "passage: "

    assert record_model_fixture.prefix_tokens(path, "passage: ") == 2
    assert record_model_fixture.prefix_tokens(path, "") == 0
    assert record_model_fixture.expected_limit("embedder", Profile, facts, path) == 512 - 2 - 2
    assert record_model_fixture.expected_limit("reranker", Profile, facts, path) == 512 - 64 - 3


# ---- the reference -----------------------------------------------------------------------------------------------------


def test_cls_pooling_reads_the_first_token_and_mean_pooling_averages_the_tokens_the_mask_keeps():
    hidden = np.array([[3.0, 4.0], [6.0, 8.0], [100.0, 100.0]])

    assert pool(hidden, [1, 1, 0], "cls", normalize=False).tolist() == [3.0, 4.0]
    assert pool(hidden, [1, 1, 0], "mean", normalize=False).tolist() == [4.5, 6.0]
    assert pool(hidden, [1, 1, 1], "mean", normalize=False).tolist() == pytest.approx([109 / 3, 112 / 3])
    assert pool(hidden, [1, 1, 0], "cls", normalize=True).tolist() == pytest.approx([0.6, 0.8])
    assert pool(hidden, [1, 1, 0], "mean", normalize=True).tolist() == pytest.approx([0.6, 0.8])


def test_the_score_of_a_pair_is_the_one_logit_or_the_positive_one_of_two():
    assert pick_score(np.array([[2.5]]), "single") == 2.5
    assert pick_score(np.array([[-1.0, 3.5]]), "pair") == 3.5
    assert pick_score(np.array([[7.0, 1.0]]), "single") == 7.0  # the layout is the profile's, not guessed from the shape


# ---- what the matrix tests are built from ----------------------------------------------------------------------------------


def test_a_profile_differs_from_the_fixture_by_the_fields_that_are_not_equal_and_a_width_it_does_not_know_yet_is_no_difference():
    resolved = profile_for("a/b")
    expected = {
        "pooling": "cls", "input_names": ["input_ids", "attention_mask", "token_type_ids"], "native_dims": 384,
        "window": 512, "query_prefix": "",
    }

    assert support.profile_differences(expected, resolved) == {}
    assert support.profile_differences(expected | {"pooling": "mean", "query_prefix": "query: "}, resolved) == {
        "pooling": ("mean", "cls"), "query_prefix": ("query: ", ""),
    }
    assert support.profile_differences({"input_names": ["input_ids", "attention_mask"]}, resolved) == {
        "input_names": (["attention_mask", "input_ids"], ["attention_mask", "input_ids", "token_type_ids"]),
    }


@pytest.mark.parametrize(("measured", "recorded", "within"), [
    (370.0, 370, True), (444.0, 370, True), (444.1, 370, False), (296.0, 370, True), (295.9, 370, False),
    (1843.2, 1536, True), (1843.3, 1536, False), (1228.8, 1536, True), (1228.7, 1536, False),
    (132.0, 100, True), (132.1, 100, False), (68.0, 100, True), (67.9, 100, False),
])
def test_the_gpu_memory_of_an_engine_may_differ_from_the_table_by_a_fifth_or_by_32_mebibytes_whichever_is_more(
    measured, recorded, within,
):
    assert support.within_gpu_memory(measured, recorded) is within


def test_a_word_that_is_one_token_is_found_in_the_tokenizer_and_a_memory_of_an_exact_size_is_made_with_it():
    class Counter:
        def count_tokens(self, texts):  # 'a' is one token, any other word two
            return [sum(1 if word == "a" else 2 for word in text.split()) for text in texts]

    class WholeWords:
        def count_tokens(self, texts):
            return [len(text.split()) for text in texts]

    def reads(memory):
        return memory.content

    assert support.one_token_word(Counter()) == "a"
    memory = support.memory_of_size(WholeWords(), 40, reads)
    assert (memory.content.split()[0], len(memory.content.split())) == ("a", 40)
    with pytest.raises(AssertionError, match="none of the common words"):
        support.one_token_word(type("Never", (), {"count_tokens": lambda self, texts: [3 for _ in texts]})())


def test_the_recorder_keeps_the_room_for_a_query_that_the_server_keeps_by_default():
    assert Settings.model_fields["MEMORY_QUERY_RESERVED_TOKENS"].default == record_model_fixture.QUERY_RESERVE


# ---- the survey, the cut vectors and the second file of a model ---------------------------------------------------------------

SURVEY = [
    {
        "repo": "intfloat/e5-small-v2", "onnx_repo": "Xenova/e5-small-v2", "sha": "a" * 40, "kind": "embedder",
        "pooling": "mean", "normalize": True, "prompts": {"query": "query: ", "document": "passage: "}, "window": 512,
        "native_dims": 384, "logits": "n/a", "licence": "mit", "supported": True,
    },
    {
        "repo": "nomic-ai/nomic-embed-text-v1.5", "onnx_repo": "nomic-ai/nomic-embed-text-v1.5", "sha": "b" * 40,
        "kind": "embedder", "pooling": "mean", "normalize": False, "window": 2048, "native_dims": 768, "logits": "n/a",
        "prompts": {"query": "search_query: ", "document": "search_document: "}, "licence": "apache-2.0", "supported": True,
    },
    {
        "repo": "BAAI/bge-reranker-v2-m3", "onnx_repo": "onnx-community/bge-reranker-v2-m3-ONNX", "sha": "c" * 40,
        "kind": "reranker", "window": 8192, "logits": "single", "prompts": "n/a",
        "licence": "apache-2.0 (inherited; the mirror declares none)", "supported": True,
    },
]


def test_the_survey_is_searched_by_the_id_a_user_types_and_then_by_the_mirror_that_holds_the_onnx_files(tmp_path):
    path = tmp_path / "survey.json"
    path.write_text(json.dumps(SURVEY), encoding="utf-8")

    assert record_model_fixture.survey_record(path, "intfloat/e5-small-v2")["onnx_repo"] == "Xenova/e5-small-v2"
    assert record_model_fixture.survey_record(path, "Xenova/e5-small-v2")["repo"] == "intfloat/e5-small-v2"
    assert record_model_fixture.survey_record(path, "BAAI/bge-reranker-v2-m3")["sha"] == "c" * 40
    with pytest.raises(SystemExit, match="x/unknown is not in the survey"):
        record_model_fixture.survey_record(path, "x/unknown")


def test_the_profile_of_the_survey_is_the_table_with_what_the_model_files_say_and_the_differences_are_named():
    table = profile_for("x/e5")  # a model that the table does not list: the default profile

    embedder = record_model_fixture.surveyed_profile(table, SURVEY[0], "embedder")
    reranker = record_model_fixture.surveyed_profile(profile_for("x/rank"), SURVEY[2], "reranker")

    assert (embedder.pooling, embedder.normalize, embedder.query_prefix, embedder.document_prefix) == (
        "mean", True, "query: ", "passage: ",
    )
    assert (embedder.window, embedder.native_dims, reranker.window, reranker.logits) == (512, 384, 512, "single")
    assert record_model_fixture.profile_notes(table, embedder) == [
        f"pooling: the table says {table.pooling!r}, the survey says 'mean'",
        f"query_prefix: the table says {table.query_prefix!r}, the survey says 'query: '",
        f"document_prefix: the table says {table.document_prefix!r}, the survey says 'passage: '",
        f"native_dims: the table says {table.native_dims!r}, the survey says 384",
    ]
    assert record_model_fixture.profile_notes(embedder, embedder) == []


def test_a_vector_is_cut_to_its_first_components_after_the_layer_norm_when_the_card_asks_for_it():
    pooled = np.array([3.0, 4.0, 12.0, 84.0])

    plain = cut(pooled, 2, layer_norm_first=False)
    normed = cut(pooled, 2, layer_norm_first=True)
    centred = pooled - pooled.mean()
    expected = (centred / np.sqrt(centred.var() + 1e-5))[:2]

    assert plain.tolist() == pytest.approx([0.6, 0.8])
    assert normed.tolist() == pytest.approx((expected / np.linalg.norm(expected)).tolist())
    assert np.linalg.norm(normed) == pytest.approx(1.0)


def cut_fixture(**changes):
    fixture = {
        "slug": "a--b", "kind": "embedder", "repository": "a/b", "revision": "r",
        "profile": {"matryoshka_dims": [4, 2], "native_dims": 4},
        "golden": [{"text": "x", "vector": [1, 0, 0, 0], "query_vector": [1, 0, 0, 0]}] * 2,
        "pairs": [{"query": "q", "passage": "p"}], "expected_limit": 510,
        "onnx_sha256": "0" * 64, "licence": "mit", "gpu_memory_mib": 1,
        "tokenizer": {"pad_token": "[PAD]", "pad_id": 0, "single_special_tokens": 2, "pair_special_tokens": 3},
    }
    return fixture | changes


def test_the_cut_vectors_and_the_second_file_of_a_fixture_follow_the_format_and_a_model_that_can_be_cut_needs_them():
    good = cut_fixture(matryoshka={"2": [[1, 0], [0, 1]]}, onnx_data_sha256="f" * 64)

    assert model_fixtures.problems(good) == []
    assert model_fixtures.incomplete(good) == []
    assert model_fixtures.incomplete(cut_fixture()) == ["missing key 'matryoshka' (the profile names narrower widths)"]
    assert model_fixtures.problems(cut_fixture(onnx_data_sha256="xyz")) == ["onnx_data_sha256 must be 64 lowercase hexadecimal digits"]
    assert model_fixtures.problems(cut_fixture(onnx_repository="Xenova/e5-small-v2")) == []
    assert model_fixtures.problems(cut_fixture(onnx_repository="")) == ["onnx_repository must be a non-empty string"]
    for bad in ({"2": [[1, 0, 0]]}, {"two": [[1, 0]]}, {"2": [[1, 0]] * 3}, {"2": []}, {}, []):
        [problem] = model_fixtures.problems(cut_fixture(matryoshka=bad))
        assert problem.startswith("matryoshka")


def test_the_cut_vectors_are_written_one_line_for_each_width():
    written = record_model_fixture.dump({"profile": {}, "matryoshka": {"256": [[0.1], [0.2]], "128": [[0.3]]}, "limit": 1})

    assert written.splitlines() == [
        "{", '  "profile": {},', '  "matryoshka": {', '    "256": [[0.1], [0.2]],', '    "128": [[0.3]]', "  },", '  "limit": 1', "}",
    ]


def test_the_special_tokens_are_counted_on_a_tokenizer_that_pads_and_cuts_at_a_fixed_length(tmp_path):
    from tokenizers.processors import TemplateProcessing

    vocabulary = {"[UNK]": 0, "[PAD]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5, "good": 6, "bye": 7}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer.enable_padding(length=128, pad_id=1, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=128)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    assert tokenizer_facts(path) == {"pad_token": "[PAD]", "pad_id": 1, "single_special_tokens": 2, "pair_special_tokens": 3}


def test_the_inputs_of_a_profile_are_the_same_in_any_order_and_a_field_can_be_left_out():
    resolved = profile_for("a/b")
    shuffled = ["token_type_ids", "input_ids", "attention_mask"]

    assert support.profile_differences({"input_names": shuffled}, resolved) == {}
    assert support.profile_differences({"input_names": ["input_ids"]}, resolved) == {
        "input_names": (["input_ids"], ["attention_mask", "input_ids", "token_type_ids"]),
    }
    assert support.profile_differences({"window": 8}, resolved, ignore=("window",)) == {}


def test_a_prefix_costs_what_it_adds_in_front_of_a_text_and_not_what_it_is_alone(tmp_path):
    from tokenizers.pre_tokenizers import Metaspace

    vocabulary = {"[UNK]": 0, "▁passage:": 1, "▁": 2, "▁hello": 3, "▁world": 4}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Metaspace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    assert len(tokenizer.encode("passage: ", add_special_tokens=False).ids) == 2  # the space alone is a token
    assert record_model_fixture.prefix_tokens(path, "passage: ") == 1  # it joins the next word in front of a text
