# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The model profile and the table of supported models: today's behaviour is the default, and a bad profile is refused."""
import dataclasses
from pathlib import Path

import pytest

from app.exceptions import TensorRTStartupError
from app.repositories.embeddings import supported_models
from app.repositories.embeddings.model_profile import (
    DEFAULT_INPUT_NAMES,
    DEFAULT_WINDOW,
    LOGITS_CHOICES,
    METADATA_FILES,
    POOLING_CHOICES,
    SMALLEST_WINDOW,
    ModelMetadata,
    ModelProfile,
    ResolvedProfile,
    read_metadata,
    refusal,
    resolve_embedder_profile,
    with_engine,
)
from tests.profile_files import (
    BGE_FILES,
    CLS,
    E5,
    E5_FILES,
    MXBAI,
    MXBAI_FILES,
    NOMIC,
    NOMIC_FILES,
    PIPELINE,
    QUERY_INSTRUCTION,
    model_files,
)

BGE = "BAAI/bge-small-en-v1.5"


def test_the_default_profile_is_what_the_server_always_did():
    profile = ModelProfile(repository=BGE)

    assert dataclasses.asdict(profile) == {
        "repository": BGE,
        "revision": None,
        "pooling": "cls",
        "normalize": True,
        "query_prefix": "",
        "document_prefix": "",
        "input_names": ("input_ids", "attention_mask", "token_type_ids"),
        "window": 512,
        "native_dims": None,
        "matryoshka_dims": (),
        "logits": "single",
        "external_data": False,
        "truncation_layer_norm": False,
    }


def test_the_choices_and_constants_are_the_documented_ones():
    assert POOLING_CHOICES == ("cls", "mean")
    assert LOGITS_CHOICES == ("single", "pair")
    assert DEFAULT_INPUT_NAMES == ("input_ids", "attention_mask", "token_type_ids")
    assert DEFAULT_WINDOW == 512
    assert SMALLEST_WINDOW == 8


def test_a_profile_cannot_be_changed_after_it_is_made():
    profile = ModelProfile(repository=BGE)

    with pytest.raises(dataclasses.FrozenInstanceError):
        profile.pooling = "mean"  # type: ignore[misc]


@pytest.mark.parametrize("pooling", POOLING_CHOICES)
@pytest.mark.parametrize("logits", LOGITS_CHOICES)
def test_every_pooling_and_every_logit_layout_is_accepted(pooling, logits):
    profile = ModelProfile(repository=BGE, pooling=pooling, logits=logits, window=SMALLEST_WINDOW)

    assert (profile.pooling, profile.logits, profile.window) == (pooling, logits, SMALLEST_WINDOW)


def test_an_unknown_pooling_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="pooling must be one of cls, mean"):
        ModelProfile(repository=BGE, pooling="lasttoken")


def test_an_unknown_logit_layout_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="logits must be one of single, pair"):
        ModelProfile(repository=BGE, logits="triple")


def test_a_window_below_the_smallest_is_refused_with_the_number():
    with pytest.raises(ValueError, match="window must be at least 8 tokens"):
        ModelProfile(repository=BGE, window=SMALLEST_WINDOW - 1)


def test_a_repository_that_is_not_listed_gets_the_default_profile_with_its_revision():
    assert supported_models.profile_for("owner/unlisted", "abc123") == ModelProfile(repository="owner/unlisted", revision="abc123")
    assert supported_models.profile_for("owner/unlisted").revision is None


def test_a_listed_repository_gets_its_own_profile(monkeypatch):
    mean = ModelProfile(repository="owner/mean", pooling="mean", document_prefix="passage: ")
    monkeypatch.setitem(supported_models.SUPPORTED_MODELS, "owner/mean", mean)

    assert supported_models.profile_for("owner/mean", "ignored-revision") is mean


# --------------------------------------------------------------------------
# The profile of an embedder, read from the files next to the model
# --------------------------------------------------------------------------
def resolved(tmp_path, files, repository=BGE, entry=None, **settings):
    return resolve_embedder_profile(model_files(tmp_path, files), repository, entry, **settings)


def test_the_metadata_files_that_are_read_are_these_six():
    assert METADATA_FILES == (
        "config.json", "tokenizer_config.json", "modules.json", "1_Pooling/config.json",
        "config_sentence_transformers.json", "sentence_bert_config.json",
    )


def test_the_files_of_bge_small_resolve_to_the_profile_the_server_always_had(tmp_path):
    result = resolved(tmp_path, BGE_FILES)

    assert result.profile == ModelProfile(repository=BGE, pooling="cls", normalize=True, window=512)
    assert result.sources == {
        "pooling": "1_Pooling/config.json",
        "normalize": "modules.json",
        "query prefix": "default",
        "document prefix": "default",
        "window": "config.json",
    }


def test_the_table_alone_resolves_a_model_whose_directory_holds_no_metadata(tmp_path):
    entry = supported_models.SUPPORTED_MODELS[BGE]

    result = resolve_embedder_profile(tmp_path, BGE, entry)

    assert result.profile == dataclasses.replace(entry, window=512)
    assert result.sources == {
        "pooling": "supported-models table", "normalize": "supported-models table",
        "query prefix": "supported-models table", "document prefix": "supported-models table",
        "window": "supported-models table",
    }


def test_mean_pooling_comes_from_the_files_and_the_e5_prefixes_from_the_table(tmp_path):
    result = resolved(tmp_path, E5_FILES, E5, supported_models.SUPPORTED_MODELS[E5])

    assert result.profile == ModelProfile(
        repository=E5, pooling="mean", normalize=True, query_prefix="query: ", document_prefix="passage: ",
        window=512, native_dims=384,
    )
    assert result.sources["pooling"] == "1_Pooling/config.json"
    assert result.sources["query prefix"] == result.sources["document prefix"] == "supported-models table"


def test_a_model_that_is_not_listed_gets_no_prefix_when_its_files_name_none(tmp_path):
    result = resolved(tmp_path, E5_FILES, E5)

    assert (result.profile.query_prefix, result.profile.document_prefix) == ("", "")
    assert result.sources["query prefix"] == result.sources["document prefix"] == "default"


def test_the_prompts_of_the_model_win_over_the_table_and_a_passage_prompt_is_the_document_one(tmp_path):
    entry = ModelProfile(repository=MXBAI, query_prefix="from the table: ", document_prefix="table: ")

    result = resolved(tmp_path, MXBAI_FILES, MXBAI, entry)

    assert (result.profile.query_prefix, result.profile.document_prefix) == (QUERY_INSTRUCTION, "")
    assert result.profile.normalize is False  # no Normalize step in its pipeline
    assert result.sources["query prefix"] == "config_sentence_transformers.json query"
    assert result.sources["document prefix"] == "config_sentence_transformers.json document"
    assert result.sources["normalize"] == "modules.json"


def test_a_document_prompt_wins_over_a_passage_prompt(tmp_path):
    files = {**BGE_FILES, "config_sentence_transformers.json": {"prompts": {"passage": "p: ", "document": "d: "}}}

    assert resolved(tmp_path, files).profile.document_prefix == "d: "


@pytest.mark.parametrize("prompts", [None, [], "query", {"query": 5, "document": None}], ids=["none", "list", "text", "no text"])
def test_prompts_that_are_not_text_are_not_prompts(tmp_path, prompts):
    files = {**BGE_FILES, "config_sentence_transformers.json": {"prompts": prompts}}

    assert (resolved(tmp_path, files).profile.query_prefix, resolved(tmp_path, files).profile.document_prefix) == ("", "")


def test_the_setting_wins_over_the_files_and_the_table_and_a_blank_one_does_not(tmp_path):
    entry = supported_models.SUPPORTED_MODELS[E5]

    set_all = resolved(
        tmp_path, E5_FILES, E5, entry, pooling="cls", query_prefix="Q> ", document_prefix="D> ",
    )
    blank = resolved(tmp_path, E5_FILES, E5, entry, pooling="", query_prefix="", document_prefix="")

    assert (set_all.profile.pooling, set_all.profile.query_prefix, set_all.profile.document_prefix) == ("cls", "Q> ", "D> ")
    assert [set_all.sources[field] for field in ("pooling", "query prefix", "document prefix")] == ["setting"] * 3
    assert (blank.profile.pooling, blank.profile.query_prefix, blank.profile.document_prefix) == ("mean", "query: ", "passage: ")


@pytest.mark.parametrize(("limits", "window", "source"), [
    ({"positions": 512, "tokenizer": 512, "sentences": 512}, 512, "config.json"),
    ({"positions": 512, "tokenizer": 512, "sentences": 256}, 256, "sentence_bert_config.json"),  # all-MiniLM-L6-v2
    ({"positions": 2048, "tokenizer": 8192, "sentences": 8192}, 2048, "config.json"),  # nomic
    ({"positions": 8194, "tokenizer": 8192, "sentences": 8192}, 8192, "tokenizer_config.json"),
    ({"positions": 1024, "tokenizer": 4096, "sentences": 2048}, 1024, "config.json"),
    ({"positions": 4096, "tokenizer": 1024, "sentences": 2048}, 1024, "tokenizer_config.json"),
])
def test_the_window_is_the_smallest_limit_the_files_give_when_the_cap_allows_it(tmp_path, limits, window, source):
    files = {
        **BGE_FILES,
        "config.json": {"max_position_embeddings": limits["positions"]},
        "tokenizer_config.json": {"model_max_length": limits["tokenizer"]},
        "sentence_bert_config.json": {"max_seq_length": limits["sentences"]},
    }

    result = resolved(tmp_path, files, window_cap=10_000)

    assert result.profile.window == window
    assert result.sources["window"] == source


def test_the_cap_limits_the_window_and_is_named_as_its_source(tmp_path):
    result = resolved(tmp_path, NOMIC_FILES, NOMIC, window_cap=512)

    assert result.profile.window == 512
    assert result.sources["window"] == "setting MODEL_WINDOW_CAP"


def test_a_cap_equal_to_the_window_leaves_the_file_as_its_source(tmp_path):
    assert resolved(tmp_path, BGE_FILES, window_cap=512).sources["window"] == "config.json"


@pytest.mark.parametrize(("model_type", "window"), [
    ("xlm-roberta", 512), ("roberta", 512), ("mpnet", 512), ("camembert", 512), ("bert", 514),
])
def test_two_positions_of_a_roberta_style_table_are_not_tokens(tmp_path, model_type, window):
    files = {**BGE_FILES, "config.json": {"model_type": model_type, "max_position_embeddings": 514}}
    files.pop("tokenizer_config.json")
    files.pop("sentence_bert_config.json")

    assert resolved(tmp_path, files, window_cap=10_000).profile.window == window


@pytest.mark.parametrize(("value", "window"), [
    (999_999, 999_999),  # a real limit, if an odd one
    (10**6, 512),  # what a tokenizer file says when it sets none is far above any window
    (10**30, 512), (0, 512), (-5, 512), (True, 512), ("512", 512), (None, 512), (3.5, 512),
])
def test_a_limit_that_is_not_a_whole_number_in_range_is_not_a_limit(tmp_path, value, window):
    files = {**BGE_FILES, "tokenizer_config.json": {"model_max_length": value}}
    del files["config.json"], files["sentence_bert_config.json"]  # the tokenizer's limit is the one tried

    assert resolved(tmp_path, files, BGE, ModelProfile(repository=BGE), window_cap=1_000_000).profile.window == window


def test_all_three_limits_missing_leaves_the_window_to_the_table(tmp_path):
    files = {name: BGE_FILES[name] for name in ("modules.json", "1_Pooling/config.json")}

    result = resolved(tmp_path, files, BGE, ModelProfile(repository=BGE, window=384))

    assert (result.profile.window, result.sources["window"]) == (384, "supported-models table")


def test_a_limit_of_the_table_is_capped_like_a_limit_of_the_files(tmp_path):
    result = resolve_embedder_profile(tmp_path, NOMIC, supported_models.SUPPORTED_MODELS[NOMIC], window_cap=1024)

    assert (result.profile.window, result.sources["window"]) == (1024, "setting MODEL_WINDOW_CAP")


def test_what_the_table_knows_about_matryoshka_is_kept_in_the_resolved_profile(tmp_path):
    result = resolved(tmp_path, NOMIC_FILES, NOMIC, supported_models.SUPPORTED_MODELS[NOMIC], window_cap=4096)

    assert result.profile == ModelProfile(
        repository=NOMIC, pooling="mean", normalize=False, query_prefix="search_query: ",
        document_prefix="search_document: ", window=2048, native_dims=768,
        matryoshka_dims=(768, 512, 256, 128, 64), truncation_layer_norm=True,
    )
    assert result.sources["pooling"] == "1_Pooling/config.json"


def test_the_repository_asked_for_names_the_profile_not_the_table_line(tmp_path):
    result = resolve_embedder_profile(tmp_path, "mirror/e5", supported_models.SUPPORTED_MODELS[E5])

    assert result.profile.repository == "mirror/e5"


# ---- what is refused ----
def test_last_token_pooling_is_refused_with_a_clear_error(tmp_path):
    files = {**BGE_FILES, "1_Pooling/config.json": {**CLS, "pooling_mode_cls_token": False, "pooling_mode_lasttoken": True}}

    with pytest.raises(TensorRTStartupError) as refused:
        resolved(tmp_path, files)

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        "the model asks for last-token pooling (a decoder model), which the embedder does not run (it pools with "
        "cls or mean); choose another model, or set EMBEDDING_POOLING to the pooling the model card says"
    )


@pytest.mark.parametrize("flag", ["pooling_mode_max_tokens", "pooling_mode_mean_sqrt_len_tokens", "pooling_mode_weightedmean_tokens"])
def test_a_pooling_mode_the_embedder_does_not_run_is_refused_by_name(tmp_path, flag):
    mode = {"pooling_mode_max_tokens": "max", "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len",
            "pooling_mode_weightedmean_tokens": "weightedmean"}[flag]
    files = {**BGE_FILES, "1_Pooling/config.json": {flag: True, "pooling_mode_cls_token": False}}

    with pytest.raises(TensorRTStartupError, match=f"the model asks for {mode} pooling, which the embedder does not run"):
        resolved(tmp_path, files)


def test_a_setting_can_take_the_pooling_of_a_model_whose_files_ask_for_another(tmp_path):
    files = {**BGE_FILES, "1_Pooling/config.json": {"pooling_mode_lasttoken": True}}

    assert resolved(tmp_path, files, pooling="mean").profile.pooling == "mean"


@pytest.mark.parametrize(("config", "found"), [
    ({**CLS, "pooling_mode_mean_tokens": True}, "2 pooling modes (cls, mean)"),
    ({**CLS, "pooling_mode_mean_tokens": True, "pooling_mode_lasttoken": True}, "3 pooling modes (cls, mean, lasttoken)"),
    ({"pooling_mode_cls_token": False}, "0 pooling modes (none)"),
    ({"pooling_mode_cls_token": "true"}, "0 pooling modes (none)"),  # a flag is a JSON true, nothing else
])
def test_a_pooling_file_that_does_not_name_exactly_one_mode_is_refused(tmp_path, config, found):
    files = {**BGE_FILES, "1_Pooling/config.json": config}

    with pytest.raises(TensorRTStartupError) as refused:
        resolved(tmp_path, files)

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{tmp_path / '1_Pooling/config.json'} turns on {found}; the embedder needs exactly one of cls and mean"
    )


@pytest.mark.parametrize(("modules", "named"), [
    ([*PIPELINE, {"type": "sentence_transformers.models.Dense"}], "Dense"),
    ([{"type": "sentence_transformers.models.Transformer"}, {"type": "x.LayerNorm"}, {"type": "x.Asym"}], "LayerNorm, Asym"),
    ([], "none"),
    ({"type": "sentence_transformers.models.Pooling"}, "none"),
    (["Transformer"], "'Transformer'"),
    ([{"name": "0"}], "{'name': '0'}"),
], ids=["dense", "two", "empty", "an object", "a name", "no type"])
def test_a_pipeline_with_a_step_the_embedder_does_not_run_is_refused(tmp_path, modules, named):
    files = {**BGE_FILES, "modules.json": modules}

    with pytest.raises(TensorRTStartupError) as refused:
        resolved(tmp_path, files)

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{tmp_path / 'modules.json'} lists steps the embedder does not run ({named}); it runs "
        "Transformer, Pooling, Normalize only, so the vectors would not be the model's"
    )


def test_a_model_that_nothing_describes_is_refused_with_every_missing_field_named(tmp_path):
    with pytest.raises(TensorRTStartupError) as refused:
        resolve_embedder_profile(tmp_path, "owner/unknown", None)

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"the files of owner/unknown in {tmp_path} do not say its pooling, normalize, window, and it is not in the "
        "table of supported models (docs/gpu-models.md), so the server will not guess them. Use a listed model, or add "
        "the model's sentence-transformers files (modules.json, 1_Pooling/config.json) next to its model files."
    )


@pytest.mark.parametrize(("without", "named"), [
    ("1_Pooling/config.json", "pooling"),
    ("modules.json", "normalize"),
    (("config.json", "tokenizer_config.json", "sentence_bert_config.json"), "window"),
])
def test_only_the_fields_that_nothing_says_are_named(tmp_path, without, named):
    dropped = {without} if isinstance(without, str) else set(without)
    files = {name: value for name, value in BGE_FILES.items() if name not in dropped}

    with pytest.raises(TensorRTStartupError) as refused:
        resolved(tmp_path, files, "owner/unknown")

    assert f"do not say its {named}, and it is not in the table" in str(refused.value)


def test_a_setting_for_the_pooling_is_enough_when_the_files_leave_only_that_unsaid(tmp_path):
    files = {name: value for name, value in BGE_FILES.items() if name != "1_Pooling/config.json"}

    assert resolved(tmp_path, files, "owner/unknown", pooling="mean").profile.pooling == "mean"


@pytest.mark.parametrize("limit", [1, 4, 7])  # a limit of 1 is a whole number in range, so it is a limit; 8 is the least a profile holds
def test_a_window_the_profile_cannot_hold_is_refused_with_the_file_that_gave_it(tmp_path, limit):
    files = {**BGE_FILES, "sentence_bert_config.json": {"max_seq_length": limit}}

    with pytest.raises(TensorRTStartupError) as refused:
        resolved(tmp_path, files)

    assert refused.value.cause == "model-unsupported"
    assert str(refused.value) == (
        f"{BGE} cannot be used: window must be at least 8 tokens (sentence_bert_config.json gives {limit})"
    )


def test_the_smallest_window_a_profile_holds_is_accepted(tmp_path):
    files = {**BGE_FILES, "sentence_bert_config.json": {"max_seq_length": 8}}

    assert resolved(tmp_path, files).profile.window == 8


# ---- what cannot be read ----
@pytest.mark.parametrize("name", METADATA_FILES)
def test_a_metadata_file_that_is_not_json_is_refused_naming_it_and_the_directory(tmp_path, name):
    model_files(tmp_path, BGE_FILES)
    (tmp_path / name).write_text("{not json")

    with pytest.raises(TensorRTStartupError) as refused:
        resolve_embedder_profile(tmp_path, BGE, None)

    assert refused.value.cause == "model-unavailable"
    assert str(refused.value).startswith(f"{tmp_path / name} cannot be read as model metadata (JSONDecodeError: ")
    assert str(refused.value).endswith(f"Delete {tmp_path} to fetch the model again.")


@pytest.mark.parametrize("content", [b"\xff\xfe\x00", b"[" * 100_000, b" " * (1 << 20) + b"{}"], ids=["bytes", "nesting", "size"])
def test_a_metadata_file_that_cannot_be_parsed_or_is_too_large_is_refused(tmp_path, content):
    model_files(tmp_path, BGE_FILES)
    (tmp_path / "config.json").write_bytes(content)

    with pytest.raises(TensorRTStartupError, match="cannot be read as model metadata") as refused:
        resolve_embedder_profile(tmp_path, BGE, None)

    assert refused.value.cause == "model-unavailable"


def test_a_metadata_file_over_the_largest_size_says_so(tmp_path):
    model_files(tmp_path, BGE_FILES)
    (tmp_path / "config.json").write_bytes(b" " * (1 << 20) + b"{}")

    with pytest.raises(TensorRTStartupError) as refused:
        read_metadata(tmp_path)

    assert str(refused.value) == (
        f"{tmp_path / 'config.json'} cannot be read as model metadata (ValueError: more than 1048576 bytes). "
        f"Delete {tmp_path} to fetch the model again."
    )


def test_a_pooling_file_that_names_nothing_is_a_file_that_says_nothing_and_the_table_decides(tmp_path):
    files = {**BGE_FILES, "1_Pooling/config.json": {}}

    assert read_metadata(model_files(tmp_path, files)).pooling is None
    assert resolve_embedder_profile(tmp_path, BGE, ModelProfile(repository=BGE, pooling="mean")).profile.pooling == "mean"


def test_a_metadata_file_that_is_exactly_the_largest_size_is_read(tmp_path):
    model_files(tmp_path, BGE_FILES)
    body = b'{"max_position_embeddings": 128}'
    (tmp_path / "config.json").write_bytes(body + b" " * ((1 << 20) - len(body)))

    assert read_metadata(tmp_path).window == 128


def test_a_link_to_nothing_is_a_file_that_is_not_there(tmp_path):
    model_files(tmp_path, BGE_FILES)
    (tmp_path / "config.json").unlink()
    (tmp_path / "config.json").symlink_to(tmp_path / "gone")

    assert read_metadata(tmp_path).window == 512  # the tokenizer and sentence-transformers files say it


def test_a_metadata_file_that_cannot_be_opened_is_refused(tmp_path, monkeypatch):
    model_files(tmp_path, BGE_FILES)
    real_open = Path.open

    def denied(self, *args, **kwargs):
        if self.name == "config.json" and self.parent == tmp_path:
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", denied)

    with pytest.raises(TensorRTStartupError, match="PermissionError") as refused:
        read_metadata(tmp_path)

    assert refused.value.cause == "model-unavailable"
    assert str(refused.value) == (
        f"{tmp_path / 'config.json'} cannot be read as model metadata "
        f"(PermissionError: [Errno 13] Permission denied). Delete {tmp_path} to fetch the model again."
    )


JSON_OBJECTS = [name for name in METADATA_FILES if name != "modules.json"]  # modules.json is a list


@pytest.mark.parametrize("name", JSON_OBJECTS)
def test_a_metadata_file_that_is_not_an_object_is_refused(tmp_path, name):
    model_files(tmp_path, BGE_FILES)
    (tmp_path / name).write_text("[1, 2]")

    with pytest.raises(TensorRTStartupError) as refused:
        read_metadata(tmp_path)

    assert refused.value.cause == "model-unavailable"
    assert str(refused.value) == f"{tmp_path / name} is not a JSON object. Delete {tmp_path} to fetch the model again."


def test_what_the_files_say_is_listed_field_by_field(tmp_path):
    model_files(tmp_path, MXBAI_FILES)

    assert read_metadata(tmp_path) == ModelMetadata(
        pooling="cls", normalize=False, query_prompt=QUERY_INSTRUCTION, document_prompt="", window=512,
        window_source="config.json",
    )
    assert read_metadata(tmp_path / "nothing") == ModelMetadata()


# ---- the profile as the engine completes it, and as the log shows it ----
def test_the_engine_adds_the_inputs_it_takes_and_the_width_it_gives(tmp_path):
    first = resolved(tmp_path, BGE_FILES)

    done = with_engine(first, input_names=("input_ids", "attention_mask"), native_dims=384)

    assert done.profile == dataclasses.replace(first.profile, input_names=("input_ids", "attention_mask"), native_dims=384)
    assert done.sources == {**first.sources, "inputs": "the engine", "native width": "the engine"}
    assert first.profile.native_dims is None  # the first one is not changed


def test_the_one_line_of_the_log_holds_the_whole_profile_with_its_sources(tmp_path):
    entry = supported_models.SUPPORTED_MODELS[NOMIC]
    done = with_engine(resolved(tmp_path, NOMIC_FILES, NOMIC, entry), input_names=DEFAULT_INPUT_NAMES, native_dims=768)

    assert done.describe() == (
        f"{NOMIC}: pooling mean, not normalised, query prefix 'search_query: ', document prefix 'search_document: ', "
        "inputs input_ids, attention_mask, token_type_ids, window 512 tokens, native width 768, "
        "cut to 768, 512, 256, 128, 64, layer norm before the cut "
        "(pooling from 1_Pooling/config.json; normalize from modules.json; "
        "query prefix from supported-models table; document prefix from supported-models table; "
        "window from setting MODEL_WINDOW_CAP; inputs from the engine; native width from the engine)"
    )


def test_a_profile_that_has_not_met_the_engine_says_its_width_is_not_read_and_it_is_not_cut(tmp_path):
    line = resolved(tmp_path, BGE_FILES).describe()

    assert "normalised, query prefix '', document prefix ''," in line
    assert ", native width not read, cut to none (" in line
    assert "layer norm" not in line


def test_a_resolved_profile_is_made_of_a_profile_and_its_sources():
    profile = ModelProfile(repository=BGE)

    assert ResolvedProfile(profile, {}).profile is profile
    assert refusal("x").cause == "model-unsupported"


# ---- the table ----
@pytest.mark.parametrize("repository", sorted(supported_models.SUPPORTED_MODELS))
def test_every_line_of_the_table_is_a_complete_profile_named_for_its_repository(repository):
    line = supported_models.SUPPORTED_MODELS[repository]

    assert line.repository == repository
    assert line.native_dims is not None
    assert line.native_dims > 0
    assert line.window >= SMALLEST_WINDOW
    assert line.pooling in POOLING_CHOICES
    assert all(0 < dims <= line.native_dims for dims in line.matryoshka_dims)
    assert line.truncation_layer_norm <= bool(line.matryoshka_dims)  # a layer norm only comes with a cut
    assert line.revision is None  # a pin is in the model files, not in the table
    assert line.input_names == DEFAULT_INPUT_NAMES  # the inputs are the engine's to say


def test_the_table_lists_the_bge_models_with_cls_pooling_and_no_prefix():
    bge = {name: line for name, line in supported_models.SUPPORTED_MODELS.items() if "bge" in name}

    assert {name: line.native_dims for name, line in bge.items()} == {
        "BAAI/bge-small-en-v1.5": 384, "BAAI/bge-base-en-v1.5": 768, "BAAI/bge-large-en-v1.5": 1024,
        "Xenova/bge-small-en-v1.5": 384,
    }
    assert all((line.pooling, line.normalize, line.query_prefix, line.document_prefix, line.window, line.matryoshka_dims)
               == ("cls", True, "", "", 512, ()) for line in bge.values())


def test_the_table_lists_the_e5_models_with_mean_pooling_and_the_two_prefixes():
    e5 = {name: line for name, line in supported_models.SUPPORTED_MODELS.items() if "e5" in name}

    assert {name: line.native_dims for name, line in e5.items()} == {
        "intfloat/e5-small-v2": 384, "intfloat/e5-base-v2": 768, "intfloat/e5-large-v2": 1024,
        "intfloat/multilingual-e5-small": 384, "intfloat/multilingual-e5-base": 768,
        "intfloat/multilingual-e5-large": 1024, "Xenova/e5-small-v2": 384,
    }
    assert all((line.pooling, line.normalize, line.query_prefix, line.document_prefix, line.window, line.matryoshka_dims)
               == ("mean", True, "query: ", "passage: ", 512, ()) for line in e5.values())


def test_the_table_lists_nomic_with_its_prefixes_widths_and_layer_norm():
    assert supported_models.SUPPORTED_MODELS[NOMIC] == ModelProfile(
        repository=NOMIC, pooling="mean", normalize=False, query_prefix="search_query: ",
        document_prefix="search_document: ", window=2048, native_dims=768,
        matryoshka_dims=(768, 512, 256, 128, 64), truncation_layer_norm=True,
    )


def test_the_table_has_exactly_these_models():
    assert sorted(supported_models.SUPPORTED_MODELS) == sorted([
        "BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5", "Xenova/bge-small-en-v1.5",
        "intfloat/e5-small-v2", "intfloat/e5-base-v2", "intfloat/e5-large-v2", "intfloat/multilingual-e5-small",
        "intfloat/multilingual-e5-base", "intfloat/multilingual-e5-large", "Xenova/e5-small-v2", NOMIC,
    ])
