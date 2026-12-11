# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Fetch a TensorRT model (the embedder or the cross-encoder) once from Hugging Face and keep a record of it.

A model directory holds ``onnx/model.onnx`` (the original ONNX export, never converted to a
lower precision) and ``tokenizer.json`` under a directory named after the repository. A model
whose weights do not fit in the 2 GB of a protobuf file keeps them in ``onnx/model.onnx_data``
(external data): the graph says so, and then that file is fetched and checked as well. A
``manifest.json`` beside them records the SHA-256 of every file the first time they are seen.
Later starts re-hash the files and refuse to continue when one no longer matches its record, so
a damaged or replaced file cannot silently change what the engine is built from. Files that are
already present (for example copied onto an offline host) are never downloaded.

The small files that say how a model is used (``METADATA_FILES``: its configuration and, for a
sentence-transformers model, its pooling and prompts) are fetched from the repository of the model
itself, in the call that had to download a model file and in no other, and only when the repository
has them. They are read, never executed, and are held to the manifest like the other files.

The supported models are pinned: a Hugging Face revision and the SHA-256 of each file, which a
fetched or copied file must match. Any other repository still loads, at revision ``main``, with a
warning at every start that it is not in the supported list and untested.
"""
from __future__ import annotations

import hashlib
import json
import logging
import mmap
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError
from tokenizers import Tokenizer

from app.exceptions import TensorRTStartupError
from app.utils.token_window import MODEL_WINDOW

logger = logging.getLogger(__name__)

ONNX_FILE = "onnx/model.onnx"
# The one name the weights of a model that does not fit in the ONNX file itself may have
DATA_LOCATION = "model.onnx_data"
ONNX_DATA_FILE = f"onnx/{DATA_LOCATION}"
TOKENIZER_FILE = "tokenizer.json"
MANIFEST_FILE = "manifest.json"
MAX_SEQUENCE = MODEL_WINDOW
# What a model says about itself when its repository has it (pooling, prompts): read, never run
METADATA_FILES = (
    "config.json",
    "tokenizer_config.json",
    "modules.json",
    "1_Pooling/config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
)
METADATA_MAX_BYTES = 1 << 20  # a configuration file is a few kilobytes; a larger one is not kept
# What the pad token is called when the tokenizer file does not say: ``[PAD]`` in the BERT family (WordPiece), ``<pad>`` in
# RoBERTa and XLM-RoBERTa (SentencePiece). The first one the tokenizer knows is the pad token.
PAD_TOKENS = ("[PAD]", "<pad>")

# The supported models: the revision fetched, so every installation builds engines from the same
# bytes. A repository that is not here is not supported: it loads at ``main``, untested.
# The two bge-small-en-v1.5 repositories hold the same ONNX file (identical SHA-256) and tokenizer.
PINNED_REVISIONS = {
    "Xenova/ms-marco-MiniLM-L-12-v2": "42a4a787e30451cf9dbd09080c2a5b8dde332c1e",
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "Xenova/bge-small-en-v1.5": "ea104dacec62c0de699686887e3f920caeb4f3e3",
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "Xenova/e5-small-v2": "02af79985278377e65c724a76275707cb0333c70",
    "intfloat/e5-small-v2": "02af79985278377e65c724a76275707cb0333c70",
    "intfloat/e5-base-v2": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
    "nomic-ai/nomic-embed-text-v1.5": "e9b6763023c676ca8431644204f50c2b100d9aab",
    "Snowflake/snowflake-arctic-embed-m-v1.5": "e58a8f756156a1293d763f17e3aae643474e9b8a",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "sentence-transformers/all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    "cross-encoder/ms-marco-MiniLM-L-12-v2": "7b0235231ca2674cb8ca8f022859a6eba2b1c968",
    "BAAI/bge-reranker-base": "2cfc18c9415c912f9d8155881c133215df768a70",
    "mixedbread-ai/mxbai-rerank-base-v1": "800f24c113213a187e65bde9db00c15a2bb12738",
    "Alibaba-NLP/gte-reranker-modernbert-base": "f7481e6055501a30fb19d090657df9ec1f79ab2c",
}
# The SHA-256 of each file of a supported model at its pinned revision, by repository and file name.
# A file that is fetched or copied must match; the manifest only records the files of the others.
PINNED_SHA256: dict[str, dict[str, str]] = {
    "Xenova/ms-marco-MiniLM-L-12-v2": {
        ONNX_FILE: "3a6d50ce60de831c8c68197df674eeb878d4ff34bb1aca5d1f3cb346c9075dba",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "BAAI/bge-small-en-v1.5": {
        ONNX_FILE: "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "Xenova/bge-small-en-v1.5": {
        ONNX_FILE: "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "BAAI/bge-base-en-v1.5": {
        ONNX_FILE: "9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "Xenova/e5-small-v2": {
        ONNX_FILE: "b2a43b66f7f9b6f29643a21340ad7c03d2d91e6bd5d43429a77799a9ee880eb0",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "intfloat/e5-small-v2": {
        ONNX_FILE: "b2a43b66f7f9b6f29643a21340ad7c03d2d91e6bd5d43429a77799a9ee880eb0",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "intfloat/e5-base-v2": {
        ONNX_FILE: "157f97ef1957d34f52efa26f8031371bf9043acc45460cec7ebe94631ac0e96b",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "intfloat/multilingual-e5-small": {
        ONNX_FILE: "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
        TOKENIZER_FILE: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    },
    "nomic-ai/nomic-embed-text-v1.5": {
        ONNX_FILE: "147d5aa88c2101237358e17796cf3a227cead1ec304ec34b465bb08e9d952965",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "Snowflake/snowflake-arctic-embed-m-v1.5": {
        ONNX_FILE: "bc6f7662487a0796e6f86229c8e5c3ab2f7059e08e0bb2f524125273f72171c4",
        TOKENIZER_FILE: "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
    },
    "sentence-transformers/all-MiniLM-L6-v2": {
        ONNX_FILE: "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        TOKENIZER_FILE: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    },
    "sentence-transformers/all-mpnet-base-v2": {
        ONNX_FILE: "74187b16d9c946fea252e120cfd7a12c5779d8b8b86838a2e4c56573c47941bd",
        TOKENIZER_FILE: "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842",
    },
    "cross-encoder/ms-marco-MiniLM-L-6-v2": {
        ONNX_FILE: "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "cross-encoder/ms-marco-MiniLM-L-12-v2": {
        ONNX_FILE: "2ac389ab6abe08dcbddf2c41a69b6a18853e0dca440adbc2abc1adfcee46483f",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    },
    "BAAI/bge-reranker-base": {
        ONNX_FILE: "15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b",
        TOKENIZER_FILE: "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e",
    },
    "mixedbread-ai/mxbai-rerank-base-v1": {
        ONNX_FILE: "acd44aff3ed526079ed44cffac2e549ce70805ea193d70973c98b67e09efec1a",
        TOKENIZER_FILE: "305674b4d785287feecfb5f73f24aa75e9b57c87c579cfe24fbd207987d4b4c4",
    },
    "Alibaba-NLP/gte-reranker-modernbert-base": {
        ONNX_FILE: "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93",
        TOKENIZER_FILE: "2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd",
    },
}
# Models whose ONNX export is not in their own repository: the mirror that the graph, the tokenizer
# and the weights come from. The directory and the pins are the model's, the metadata is its own.
ONNX_SOURCES = {
    "intfloat/e5-small-v2": "Xenova/e5-small-v2",
    "BAAI/bge-reranker-v2-m3": "onnx-community/bge-reranker-v2-m3-ONNX",
}
# The revision of the model's own repository (its metadata), which is not the mirror's revision
PINNED_METADATA_REVISIONS = {"intfloat/e5-small-v2": "ffb93f3bd4047442299a41ebb6fa998a38507c52"}
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?")


@dataclass(frozen=True)
class ModelFiles:
    """The verified files of the model.

    ``onnx_data`` and ``onnx_data_sha256`` are set when the weights are in a second file (external
    data): an engine is built from it together with ``onnx``, so it is part of what the engine
    depends on.
    """

    onnx: Path
    tokenizer: Path
    onnx_sha256: str
    directory: Path
    onnx_data: Path | None = None
    onnx_data_sha256: str | None = None


def model_slug(repository: str, setting: str = "EMBEDDING_MODEL") -> str:
    """The directory name for a repository id such as ``owner/name``; ``setting`` names where it was configured."""
    if not _REPOSITORY.fullmatch(repository):
        raise TensorRTStartupError(
            "model-unavailable",
            f"{setting}={repository!r} is not a Hugging Face repository id such as 'owner/name', "
            "which the TensorRT models need in order to fetch onnx/model.onnx and tokenizer.json.",
        )
    return repository.replace("/", "--")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


# Where the tensors of an ONNX file are: kind of message -> {field number: kind of message in it}.
# Weights that are not in the file are named by the ``location`` entry of a tensor's
# ``external_data``.
_ONNX_MESSAGES: dict[str, dict[int, str]] = {
    "model": {7: "graph", 25: "function"},
    "function": {7: "node", 11: "attribute"},
    "graph": {1: "node", 5: "tensor", 15: "sparse"},
    "node": {5: "attribute"},
    "attribute": {5: "tensor", 6: "graph", 10: "tensor", 11: "graph", 22: "sparse", 23: "sparse"},
    "sparse": {1: "tensor", 2: "tensor"},
    "tensor": {},
}
_EXTERNAL_DATA_FIELD = 13  # the entries (key, value) of a tensor that keeps its weights elsewhere
_VARINT, _FIXED64, _LENGTH, _FIXED32 = 0, 1, 2, 5
# A byte of a number: its 7 bits of value, and the value below which no byte follows
_PAYLOAD_BITS, _MORE_BYTES = 0x7F, 0x80
_MAX_VARINT_SHIFT = 63
Buffer = bytes | mmap.mmap
_MAX_DEPTH = 32  # a graph nested in a graph nested in ...; the real ones are two or three deep


def _varint(buffer: Buffer, position: int) -> tuple[int, int]:
    """The integer written at ``position`` and the position after it."""
    value = shift = 0
    while position < len(buffer):
        byte = buffer[position]
        position += 1
        value |= (byte & _PAYLOAD_BITS) << shift
        if byte < _MORE_BYTES:
            return value, position
        shift += 7
        if shift > _MAX_VARINT_SHIFT:
            raise ValueError("a number is longer than 64 bits")
    raise ValueError("the file ends inside a number")


def _field_span(buffer: Buffer, wire: int, position: int) -> tuple[int, int]:
    """Where the content of a field that starts at ``position`` is, and where the field ends."""
    if wire == _LENGTH:
        size, content = _varint(buffer, position)
        return content, content + size
    if wire == _VARINT:
        return position, _varint(buffer, position)[1]
    if wire == _FIXED64:
        return position, position + 8
    if wire == _FIXED32:
        return position, position + 4
    raise ValueError(f"a field has the wire type {wire}, which ONNX does not use")


def _fields(buffer: Buffer, start: int, end: int) -> Iterator[tuple[int, int, int]]:
    """The number and the span of every field of the message in ``buffer[start:end]`` that holds
    bytes (a string, a message); the numbers and the fixed-size fields are stepped over."""
    position = start
    while position < end:
        tag, position = _varint(buffer, position)
        content, stop = _field_span(buffer, tag & 7, position)
        if stop > end:
            raise ValueError("a field runs past the end of the message that holds it")
        if tag & 7 == _LENGTH:
            yield tag >> 3, content, stop
        position = stop


def _entry_location(buffer: Buffer, start: int, end: int) -> Iterator[str]:
    """The path of one ``external_data`` entry (a key and a value) when its key is ``location``."""
    fields = _fields(buffer, start, end)
    texts = {number: bytes(buffer[begin:stop]) for number, begin, stop in fields}
    if texts.get(1) == b"location":
        yield texts.get(2, b"").decode()


def _locations(buffer: Buffer, start: int, end: int, kind: str, depth: int = 0) -> Iterator[str]:
    """The path of every file that the tensors of the message of ``kind`` keep their weights in."""
    if depth > _MAX_DEPTH:
        raise ValueError("the graphs are nested too deeply")
    for number, begin, finish in _fields(buffer, start, end):
        if kind == "tensor" and number == _EXTERNAL_DATA_FIELD:
            yield from _entry_location(buffer, begin, finish)
        elif (inner := _ONNX_MESSAGES[kind].get(number)) is not None:
            yield from _locations(buffer, begin, finish, inner, depth + 1)


def external_data_locations(onnx: Path) -> set[str]:
    """The files, by the path the graph gives, that hold weights which are not in the ONNX file.

    Empty for a model with all its weights inside. The file is read through a memory map and only
    the structure is walked, so the weights themselves are never loaded. ``ValueError`` when
    ``onnx`` is not an ONNX file (``OSError`` when it cannot be read).
    """
    with (
        onnx.open("rb") as handle,
        mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buffer,
    ):
        return set(_locations(buffer, 0, len(buffer), "model"))


def _revision(repository: str) -> str:
    return PINNED_REVISIONS.get(repository, "main")


def _download(repository: str, root: Path, names: list[str]) -> list[str]:
    """Fetch each of ``names`` that is not in ``root`` yet from the repository that holds the ONNX
    export of ``repository``; return the names that were fetched."""
    source = ONNX_SOURCES.get(repository, repository)
    fetched = []
    for name in (name for name in names if not (root / name).is_file()):
        logger.info(f"Fetching {name} of {source} from Hugging Face into {root}")
        try:
            hf_hub_download(
                repo_id=source,
                filename=name,
                revision=PINNED_REVISIONS.get(repository),
                local_dir=root,
            )
        except (HfHubHTTPError, httpx.HTTPError, OSError, ValueError) as exc:
            raise TensorRTStartupError(
                "model-unavailable",
                f"cannot fetch {name} of {source} from Hugging Face ({type(exc).__name__}: {exc}). "
                f"Check the network, or copy the file to {root / name} by hand.",
            ) from exc
        fetched.append(name)
    return fetched


def _fetch_metadata(repository: str, root: Path) -> None:
    """Fetch the metadata files that the repository of the model has and ``root`` has not.

    A file that the repository does not have is nothing to report. One that cannot be fetched is
    reported and the model is used without it; one that is too large for a configuration file is
    removed.
    """
    revision = (
        PINNED_METADATA_REVISIONS.get(repository)
        if repository in ONNX_SOURCES
        else PINNED_REVISIONS.get(repository)
    )
    for name in (name for name in METADATA_FILES if not (root / name).is_file()):
        logger.info(f"Looking for {name} of {repository} on Hugging Face")
        try:
            hf_hub_download(repo_id=repository, filename=name, revision=revision, local_dir=root)
        except RemoteEntryNotFoundError:
            continue
        except (HfHubHTTPError, httpx.HTTPError, OSError, ValueError) as exc:
            logger.warning(
                f"cannot fetch {name} of {repository} from Hugging Face ({type(exc).__name__}: "
                f"{exc}); the model is used without it",
            )
            continue
        if (root / name).stat().st_size > METADATA_MAX_BYTES:
            (root / name).unlink()
            logger.warning(f"{name} of {repository} is over {METADATA_MAX_BYTES} bytes, removed")


def _record(manifest: Path, repository: str, digests: dict[str, str]) -> None:
    """Write the manifest in one step, so a process that starts at the same moment never reads half of it."""
    record = {"repository": repository, "revision": _revision(repository), "sha256": digests}
    if repository in ONNX_SOURCES:
        record["source"] = ONNX_SOURCES[repository]
    scratch = manifest.with_name(f"{manifest.name}.{os.getpid()}.tmp")
    try:
        scratch.write_text(json.dumps(record, indent=2, sort_keys=True))
        scratch.replace(manifest)
    except OSError as exc:
        scratch.unlink(missing_ok=True)
        raise TensorRTStartupError(
            "model-unavailable",
            f"cannot record the model files of {repository} in {manifest} ({type(exc).__name__}: {exc}). "
            f"Make {manifest.parent} writable.",
        ) from exc
    logger.info(f"Recorded the model files of {repository} in {manifest}: {digests}")


def _recorded_digests(manifest: Path) -> dict[str, str]:
    try:
        recorded = json.loads(manifest.read_text())["sha256"]
        if isinstance(recorded, dict):
            return recorded
        raise ValueError("the sha256 entry is not an object")  # noqa: TRY301 - caught just below
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise TensorRTStartupError(
            "model-unavailable",
            f"{manifest} cannot be read as a record of the model files ({type(exc).__name__}: {exc}). "
            f"Delete {manifest.parent} to fetch the model again.",
        ) from exc


def _check_record(root: Path, digests: dict[str, str], optional: dict[str, str]) -> bool:
    """Refuse a file that no longer matches the manifest; True when there is a manifest.

    Every file of ``digests`` must be in the manifest and match it. A file of ``optional`` need not
    be (a manifest written before the metadata was fetched does not hold it), but one that is must.
    """
    manifest = root / MANIFEST_FILE
    if not manifest.is_file():
        return False
    recorded = _recorded_digests(manifest)
    changed = [name for name, digest in digests.items() if recorded.get(name) != digest]
    changed += [name for name, digest in optional.items() if recorded.get(name, digest) != digest]
    if changed:
        raise TensorRTStartupError(
            "model-unavailable",
            f"{', '.join(changed)} in {root} no longer matches the SHA-256 recorded in {manifest}. "
            f"Delete {root} to fetch the model again.",
        )
    return True


def _data_files(onnx: Path, root: Path) -> list[str]:
    """The external data files that the graph in ``onnx`` needs (none or ``ONNX_DATA_FILE``).

    The graph is a downloaded file and names the paths it reads weights from, so a path that is not
    the one expected is refused: no other file is fetched, hashed or handed to TensorRT.
    """
    try:
        locations = external_data_locations(onnx)
    except (OSError, ValueError) as exc:
        raise TensorRTStartupError(
            "model-unavailable",
            f"{onnx} cannot be read as an ONNX model ({type(exc).__name__}: {exc}). "
            f"Delete {root} to fetch the model again.",
        ) from exc
    others = sorted(locations - {DATA_LOCATION})
    if others:
        raise TensorRTStartupError(
            "model-unavailable",
            f"the graph in {onnx} keeps weights in {', '.join(map(repr, others))}, but only "
            f"{ONNX_DATA_FILE} is supported as a file of weights beside the graph.",
        )
    return [ONNX_DATA_FILE] if locations else []


def _check_pins(repository: str, root: Path, digests: dict[str, str]) -> None:
    """Refuse a file of a supported model that is not the pinned one, whatever the manifest says."""
    pinned = PINNED_SHA256.get(repository, {})
    wrong = [name for name, digest in digests.items() if pinned.get(name, digest) != digest]
    if wrong:
        raise TensorRTStartupError(
            "model-unavailable",
            f"{', '.join(wrong)} in {root} does not match the SHA-256 that this server pins for "
            f"{repository} at revision {_revision(repository)}. "
            f"Delete {root} to fetch the model again.",
        )


def _verify(
    repository: str, root: Path, digests: dict[str, str], optional: dict[str, str] | None = None,
) -> bool:
    """Check ``digests`` against the pins and the manifest; True when the manifest holds them."""
    _check_pins(repository, root, digests)
    return _check_record(root, digests, optional or {})


def _hashes(root: Path, names: list[str]) -> dict[str, str]:
    try:
        return {name: sha256_of(root / name) for name in names}
    except OSError as exc:
        raise TensorRTStartupError(
            "model-unavailable", f"cannot read the model files in {root} ({type(exc).__name__}: {exc})",
        ) from exc


def fetch_model(
    repository: str, model_dir: str | Path, setting: str = "EMBEDDING_MODEL",
) -> ModelFiles:
    """Make sure the model files exist under ``model_dir`` and match their record; return them.

    The graph is read only after its digest has been checked, because only then is it known to be
    the file that was pinned or recorded; the data file it names is checked as soon as it is there.
    """
    root = Path(model_dir) / model_slug(repository, setting)
    if repository not in PINNED_REVISIONS:
        logger.warning(
            f"{setting}={repository} is not in the supported list, untested: it is fetched at "
            "revision main, which can change, and nothing proves that it works.",
        )
    names = [ONNX_FILE, TOKENIZER_FILE]
    fetched = _download(repository, root, names)
    digests = _hashes(root, names)
    _verify(repository, root, digests)
    data = _data_files(root / ONNX_FILE, root)
    fetched += _download(repository, root, data)
    digests |= _hashes(root, data)
    if fetched:
        _fetch_metadata(repository, root)
    optional = _hashes(root, [name for name in METADATA_FILES if (root / name).is_file()])
    if not _verify(repository, root, digests, optional):
        _record(root / MANIFEST_FILE, repository, digests | optional)
    return ModelFiles(
        root / ONNX_FILE,
        root / TOKENIZER_FILE,
        digests[ONNX_FILE],
        root,
        root / ONNX_DATA_FILE if data else None,
        digests.get(ONNX_DATA_FILE),
    )


def _pad_id(tokenizer: Tokenizer) -> int | None:
    """The id of the pad token of ``tokenizer``, or None when it has none.

    A tokenizer file may carry a padding setting, which names the id; most do not, and then the
    token is looked up by the names families give it (``PAD_TOKENS``), in the vocabulary and among
    the added tokens alike.
    """
    configured = tokenizer.padding
    if configured is not None:
        pad_id: int = configured["pad_id"]
        return pad_id
    ids = (tokenizer.token_to_id(name) for name in PAD_TOKENS)
    return next((pad_id for pad_id in ids if pad_id is not None), None)


def load_tokenizer(path: Path, truncation_strategy: str = "longest_first") -> tuple[Tokenizer, int]:
    """The tokenizer (truncating a text, or a query and document pair, to 512 tokens; no padding)
    and its pad id.

    The tokenizer can be of any family (BERT WordPiece, XLM-RoBERTa SentencePiece, ...): the pad
    id is the one the tokenizer itself gives (see ``_pad_id``), and a tokenizer that has no pad
    token is refused.

    ``truncation_strategy`` says which side of a pair gives way: ``longest_first`` cuts the longer
    one, ``only_first`` cuts the first (the reranker's query) and never the second (the memory). A
    single text is cut at its end either way.
    """
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as exc:  # the tokenizers library raises a bare Exception for a file it cannot parse
        raise TensorRTStartupError(
            "model-unavailable",
            f"the tokenizer in {path} cannot be parsed ({type(exc).__name__}: {exc}). "
            f"Delete {path.parent} to fetch the model again.",
        ) from exc
    pad_id = _pad_id(tokenizer)
    if pad_id is None:
        raise TensorRTStartupError(
            "model-unavailable", f"the tokenizer in {path} has no pad token (none of {', '.join(PAD_TOKENS)})",
        )
    tokenizer.enable_truncation(max_length=MAX_SEQUENCE, strategy=truncation_strategy)
    tokenizer.no_padding()
    return tokenizer, pad_id


def counting_tokenizer(tokenizer: Tokenizer) -> Tokenizer:
    """A copy of ``tokenizer`` that never truncates, to count the tokens of a text in full.

    The copy is a separate object, so counting on the event loop never touches the one an engine
    thread encodes with.
    """
    copy = Tokenizer.from_str(tokenizer.to_str())
    copy.no_truncation()
    copy.no_padding()
    return copy
