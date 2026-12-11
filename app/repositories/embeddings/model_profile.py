# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What the server knows about one model: how it pools, what it reads, what precedes a text.

A ``ModelProfile`` lives in the adapter layer, so no service sees a prefix or a pooling mode.
Today's values are the ones of the BGE models the server shipped with (CLS pooling, normalised
vectors, no prefix, a window of 512, one logit for a reranker): ``supported_models.profile_for``
returns them for any repository that the table of supported models does not list.

``resolve_embedder_profile`` builds the profile of an embedder from the model's own files, never
from a guess. For each field the first source that states it wins: the operator's setting, the
sentence-transformers files next to the model (``1_Pooling/config.json``, ``modules.json``,
``config_sentence_transformers.json``, ``config.json``, ``tokenizer_config.json`` and
``sentence_bert_config.json``), then the table of supported models. A model that none of them
describes is refused with the missing fields named.
"""
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from app.exceptions import TensorRTStartupError

POOLING_CHOICES = ("cls", "mean")
LOGITS_CHOICES = ("single", "pair")
KIND_CHOICES = ("embedder", "reranker")
# The inputs a BERT model reads; a model whose graph has others says so in its profile
DEFAULT_INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
# The position limit of the BERT-style models the server shipped with, which is also the cap that
# keeps today's GPU memory
DEFAULT_WINDOW = 512
SMALLEST_WINDOW = 8

# The small files next to a model that say how to use it. The paths are relative to the model's
# directory and every one is optional: a repository holds some of them, a mirror often none.
METADATA_FILES = (
    "config.json",
    "tokenizer_config.json",
    "modules.json",
    "1_Pooling/config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
)
MAX_METADATA_BYTES = 1 << 20  # the files are data of the model's author: a larger one is not read
# What a tokenizer file says when it sets no limit: ``int(1e30)``, far above any real window
NO_TOKENIZER_LIMIT = 10**6
# The pooling flags of ``1_Pooling/config.json``, and the mode each one names
POOLING_FLAGS = (
    ("pooling_mode_cls_token", "cls"),
    ("pooling_mode_mean_tokens", "mean"),
    ("pooling_mode_max_tokens", "max"),
    ("pooling_mode_mean_sqrt_len_tokens", "mean_sqrt_len"),
    ("pooling_mode_weightedmean_tokens", "weightedmean"),
    ("pooling_mode_lasttoken", "lasttoken"),
)
# The steps of a sentence-transformers pipeline that the embedder runs. Any other (a dense layer
# after the pooling, say) would change the vector, so a model that has one is refused.
KNOWN_MODULES = ("Transformer", "Pooling", "Normalize")
# Models whose position table starts after the padding index: two positions are never a token
POSITION_OFFSETS = {"roberta": 2, "xlm-roberta": 2, "mpnet": 2, "camembert": 2}
SOURCE_SETTING = "setting"
SOURCE_TABLE = "supported-models table"
SOURCE_DEFAULT = "default"


@dataclass(frozen=True)
class ModelProfile:
    """The facts about one model that the code must not guess.

    ``pooling`` and ``normalize`` say how an embedder's token vectors become one vector.
    ``query_prefix`` and ``document_prefix`` are written before a search query and before a stored
    text. ``input_names`` are the inputs of the ONNX graph and ``window`` is the most tokens the
    model reads. ``native_dims`` is the width of its vector (None until the model has been read)
    and ``matryoshka_dims`` the narrower widths it may be cut to; ``truncation_layer_norm`` is True
    for a model whose card layer-normalises the vector before it is cut (nomic-embed-text-v1.5).
    ``logits`` is the layout of a reranker's output (``single``: one score, ``pair``: not relevant
    and relevant) and ``external_data`` is True for a model whose weights are in a second file
    (``model.onnx_data``). ``kind`` tells a line of an embedder from a line of a reranker: the
    pooling, normalisation, prefixes and widths mean nothing for a reranker, ``logits`` nothing for
    an embedder.
    """

    repository: str
    revision: str | None = None
    pooling: str = "cls"
    normalize: bool = True
    query_prefix: str = ""
    document_prefix: str = ""
    input_names: tuple[str, ...] = DEFAULT_INPUT_NAMES
    window: int = DEFAULT_WINDOW
    native_dims: int | None = None
    matryoshka_dims: tuple[int, ...] = ()
    logits: str = "single"
    external_data: bool = False
    truncation_layer_norm: bool = False
    kind: str = "embedder"

    def __post_init__(self) -> None:
        if self.pooling not in POOLING_CHOICES:
            raise ValueError(f"pooling must be one of {', '.join(POOLING_CHOICES)}")
        if self.logits not in LOGITS_CHOICES:
            raise ValueError(f"logits must be one of {', '.join(LOGITS_CHOICES)}")
        if self.kind not in KIND_CHOICES:
            raise ValueError(f"kind must be one of {', '.join(KIND_CHOICES)}")
        if self.window < SMALLEST_WINDOW:
            raise ValueError(f"window must be at least {SMALLEST_WINDOW} tokens")


@dataclass(frozen=True)
class ResolvedProfile:
    """A profile and where each resolved field came from (a file, the setting or the table)."""

    profile: ModelProfile
    sources: dict[str, str]

    def describe(self) -> str:
        """The profile in one line, each resolved field with its source, for the start-up log."""
        profile = self.profile
        width = "not read" if profile.native_dims is None else str(profile.native_dims)
        cuts = ", ".join(str(dims) for dims in profile.matryoshka_dims) or "none"
        layer_norm = ", layer norm before the cut" if profile.truncation_layer_norm else ""
        sources = "; ".join(f"{field} from {source}" for field, source in self.sources.items())
        return (
            f"{profile.repository}: pooling {profile.pooling}, "
            f"{'normalised' if profile.normalize else 'not normalised'}, "
            f"query prefix {profile.query_prefix!r}, document prefix {profile.document_prefix!r}, "
            f"inputs {', '.join(profile.input_names)}, window {profile.window} tokens, "
            f"native width {width}, cut to {cuts}{layer_norm} ({sources})"
        )


@dataclass(frozen=True)
class ModelMetadata:
    """What the files of a model say; a field is None when no file says it."""

    pooling: str | None = None
    normalize: bool | None = None
    query_prompt: str | None = None
    document_prompt: str | None = None
    window: int | None = None
    window_source: str = ""


def refusal(message: str) -> TensorRTStartupError:
    """The error that ends the start of a model the server cannot serve correctly."""
    return TensorRTStartupError("model-unsupported", message)


def _read_json(directory: Path, name: str) -> Any:
    """The JSON in ``directory / name``; None without the file, a refusal when it is bad."""
    path = directory / name
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > MAX_METADATA_BYTES:
            raise ValueError(f"more than {MAX_METADATA_BYTES} bytes")  # noqa: TRY301
        return json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError) as exc:
        raise TensorRTStartupError(
            "model-unavailable",
            f"{path} cannot be read as model metadata ({type(exc).__name__}: {exc}). "
            f"Delete {directory} to fetch the model again.",
        ) from exc


def _read_object(directory: Path, name: str) -> dict[str, Any]:
    """The JSON object in a metadata file (empty when the file is not there)."""
    data = _read_json(directory, name)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TensorRTStartupError(
            "model-unavailable",
            f"{directory / name} is not a JSON object. "
            f"Delete {directory} to fetch the model again.",
        )
    return data


def _positive_int(value: Any, *, below: int | None = None) -> int | None:
    """``value`` when it is a whole number of at least 1 (and under ``below``), else None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value if below is None or value < below else None


def _pooling_of(directory: Path) -> str | None:
    """The one pooling mode that ``1_Pooling/config.json`` turns on (None without the file)."""
    config = _read_object(directory, "1_Pooling/config.json")
    if not config:
        return None
    modes = [mode for flag, mode in POOLING_FLAGS if config.get(flag) is True]
    if len(modes) != 1:
        raise refusal(
            f"{directory / '1_Pooling/config.json'} turns on {len(modes)} pooling modes "
            f"({', '.join(modes) or 'none'}); the embedder needs exactly one of "
            f"{' and '.join(POOLING_CHOICES)}",
        )
    return modes[0]


def _step_kind(step: Any) -> str:
    """The class name of a step of ``modules.json`` (the step itself when it names none)."""
    kind = str(step.get("type", "")).rpartition(".")[2] if isinstance(step, dict) else ""
    return kind or repr(step)


def _normalize_of(directory: Path) -> bool | None:
    """Whether the pipeline in ``modules.json`` ends in a normalisation (None without the file)."""
    modules = _read_json(directory, "modules.json")
    if modules is None:
        return None
    kinds = [_step_kind(step) for step in modules] if isinstance(modules, list) else []
    unknown = [kind for kind in kinds if kind not in KNOWN_MODULES]
    if unknown or not kinds:
        raise refusal(
            f"{directory / 'modules.json'} lists steps the embedder does not run "
            f"({', '.join(unknown) or 'none'}); it runs {', '.join(KNOWN_MODULES)} only, so "
            "the vectors would not be the model's",
        )
    return "Normalize" in kinds


def _prompt_of(prompts: Any, *names: str) -> str | None:
    """The first of ``names`` that ``prompts`` holds, as text."""
    if not isinstance(prompts, dict):
        return None
    return next((prompts[name] for name in names if isinstance(prompts.get(name), str)), None)


def _window_of(directory: Path) -> tuple[int | None, str]:
    """The smallest window the files give (positions, tokenizer, ST config), and which file."""
    config = _read_object(directory, "config.json")
    positions = _positive_int(config.get("max_position_embeddings"))
    offset = POSITION_OFFSETS.get(str(config.get("model_type")), 0)
    tokenizer = _read_object(directory, "tokenizer_config.json")
    sentences = _read_object(directory, "sentence_bert_config.json")
    limits = {
        "config.json": positions - offset if positions else None,
        "tokenizer_config.json": _positive_int(
            tokenizer.get("model_max_length"), below=NO_TOKENIZER_LIMIT,
        ),
        "sentence_bert_config.json": _positive_int(sentences.get("max_seq_length")),
    }
    known = {name: limit for name, limit in limits.items() if limit}
    if not known:
        return None, ""
    name = min(known, key=lambda key: known[key])
    return known[name], name


def read_metadata(directory: Path) -> ModelMetadata:
    """What the sentence-transformers and Hugging Face files in ``directory`` say of the model."""
    prompts = _read_object(directory, "config_sentence_transformers.json").get("prompts")
    window, source = _window_of(directory)
    return ModelMetadata(
        pooling=_pooling_of(directory),
        normalize=_normalize_of(directory),
        query_prompt=_prompt_of(prompts, "query"),
        document_prompt=_prompt_of(prompts, "document", "passage"),
        window=window,
        window_source=source,
    )


def _choose_pooling(
    override: str, metadata: ModelMetadata, entry: ModelProfile | None,
) -> tuple[str, str] | None:
    """The pooling mode and where it came from; None when nothing states it."""
    if override:
        return override, SOURCE_SETTING
    if metadata.pooling is not None:
        if metadata.pooling not in POOLING_CHOICES:
            raise refusal(_unsupported_pooling(metadata.pooling))
        return metadata.pooling, "1_Pooling/config.json"
    if entry is not None:
        return entry.pooling, SOURCE_TABLE
    return None


def _unsupported_pooling(mode: str) -> str:
    """The reason a pooling mode of the model's files is refused."""
    named = "last-token pooling (a decoder model)" if mode == "lasttoken" else f"{mode} pooling"
    return (
        f"the model asks for {named}, which the embedder does not run (it pools with "
        f"{' or '.join(POOLING_CHOICES)}); choose another model, or set EMBEDDING_POOLING to "
        "the pooling the model card says"
    )


def _choose_prefix(
    setting: str, prompt: str | None, listed: str | None, prompt_name: str,
) -> tuple[str, str]:
    """A prefix and where it came from: the setting, the model's prompts, the table, else none."""
    if setting:
        return setting, SOURCE_SETTING
    if prompt is not None:
        return prompt, f"config_sentence_transformers.json {prompt_name}"
    if listed is not None:
        return listed, SOURCE_TABLE
    return "", SOURCE_DEFAULT


def _choose_normalize(
    metadata: ModelMetadata, entry: ModelProfile | None,
) -> tuple[bool, str] | None:
    """Whether the vector is normalised and where that came from; None when nothing states it."""
    if metadata.normalize is not None:
        return metadata.normalize, "modules.json"
    if entry is not None:
        return entry.normalize, SOURCE_TABLE
    return None


def _choose_window(
    metadata: ModelMetadata, entry: ModelProfile | None, cap: int,
) -> tuple[int, str] | None:
    """The window (never above ``cap``) and where it came from; None when nothing states it."""
    if metadata.window is not None:
        found, source = metadata.window, metadata.window_source
    elif entry is not None:
        found, source = entry.window, SOURCE_TABLE
    else:
        return None
    return (cap, f"{SOURCE_SETTING} MODEL_WINDOW_CAP") if cap < found else (found, source)


def _not_described(
    repository: str, directory: Path, **fields: object,
) -> TensorRTStartupError:
    """The refusal of a model whose files and table line leave ``fields`` (the None ones) unsaid."""
    missing = ", ".join(name for name, value in fields.items() if value is None)
    return refusal(
        f"the files of {repository} in {directory} do not say its {missing}, and it is not in "
        "the table of supported models (docs/gpu-models.md), so the server will not guess "
        "them. Use a listed model, or add the model's sentence-transformers files "
        "(modules.json, 1_Pooling/config.json) next to its model files.",
    )


def _require_embedder(repository: str, entry: ModelProfile | None) -> None:
    """Refuse an ``EMBEDDING_MODEL`` that the table lists as another kind of model."""
    if entry is not None and entry.kind != "embedder":
        raise refusal(
            f"{repository} is a {entry.kind} in the table of supported models, not an embedder; "
            "name it in RERANKING_MODEL, or choose an embedding model for EMBEDDING_MODEL",
        )


def resolve_embedder_profile(
    directory: Path,
    repository: str,
    entry: ModelProfile | None,
    *,
    pooling: str = "",
    query_prefix: str = "",
    document_prefix: str = "",
    window_cap: int = DEFAULT_WINDOW,
) -> ResolvedProfile:
    """The profile of the embedder whose files are in ``directory``.

    ``entry`` is the model's line in the table of supported models (None when it has none). The
    operator's ``pooling``, ``query_prefix`` and ``document_prefix`` are blank to take the
    model's own, and no window is read above ``window_cap``. A model whose pooling,
    normalisation or window nothing states is refused, with those fields named; so is one the
    embedder cannot run.
    """
    _require_embedder(repository, entry)
    metadata = read_metadata(directory)
    pooling_choice = _choose_pooling(pooling, metadata, entry)
    normalize_choice = _choose_normalize(metadata, entry)
    window_choice = _choose_window(metadata, entry, window_cap)
    if pooling_choice is None or normalize_choice is None or window_choice is None:
        raise _not_described(
            repository, directory,
            pooling=pooling_choice, normalize=normalize_choice, window=window_choice,
        )
    mode, mode_source = pooling_choice
    normalize, normalize_source = normalize_choice
    window, window_source = window_choice
    queried, query_source = _choose_prefix(
        query_prefix, metadata.query_prompt, entry.query_prefix if entry else None, "query",
    )
    documented, document_source = _choose_prefix(
        document_prefix, metadata.document_prompt,
        entry.document_prefix if entry else None, "document",
    )
    try:
        profile = replace(
            entry or ModelProfile(repository=repository),  # a table line names its repository
            pooling=mode,
            normalize=normalize,
            query_prefix=queried,
            document_prefix=documented,
            window=window,
        )
    except ValueError as exc:  # the one limit a profile enforces: room for a text at all
        reason = f"{exc} ({window_source} gives {window})"
        raise refusal(f"{repository} cannot be used: {reason}") from exc
    sources = {
        "pooling": mode_source,
        "normalize": normalize_source,
        "query prefix": query_source,
        "document prefix": document_source,
        "window": window_source,
    }
    return ResolvedProfile(profile, sources)


def with_files(resolved: ResolvedProfile, *, external_data: bool) -> ResolvedProfile:
    """The profile once the model's files are known: whether its weights are in a second file."""
    sources = {**resolved.sources, "external data": "the model files"}
    return ResolvedProfile(replace(resolved.profile, external_data=external_data), sources)


def with_engine(
    resolved: ResolvedProfile, *, input_names: tuple[str, ...], native_dims: int,
) -> ResolvedProfile:
    """The profile once the engine has said what it reads and how wide its vector is."""
    sources = {**resolved.sources, "inputs": "the engine", "native width": "the engine"}
    profile = replace(resolved.profile, input_names=input_names, native_dims=native_dims)
    return ResolvedProfile(profile, sources)
