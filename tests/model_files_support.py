# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The stand-ins for the tests of the model files: tiny files, and the one remote call (the download from Hugging Face)."""
import hashlib
from pathlib import Path

from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_model import (
    DATA_LOCATION,
    ONNX_DATA_FILE,
    ONNX_FILE,
    PINNED_REVISIONS,
    PINNED_SHA256,
    TOKENIZER_FILE,
)
from tests.onnx_support import onnx_bytes

REPOSITORY = "acme/tiny-encoder"
SLUG = "acme--tiny-encoder"
# The files of a model that keeps its weights in the ONNX file, and of one that keeps them in a second file
CONTENT = {ONNX_FILE: onnx_bytes(), TOKENIZER_FILE: b'{"the": "tokenizer"}'}
SPLIT_CONTENT = {**CONTENT, ONNX_FILE: onnx_bytes(DATA_LOCATION), ONNX_DATA_FILE: b"the weights"}
DIGESTS = {name: hashlib.sha256(content).hexdigest() for name, content in CONTENT.items()}
SPLIT_DIGESTS = {name: hashlib.sha256(content).hexdigest() for name, content in SPLIT_CONTENT.items()}
LOGGER = "app.repositories.embeddings.tensorrt_model"


def write_model(root: Path, *names: str, contents: dict[str, bytes] = CONTENT) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(contents[name])


def offline(tmp_path: Path, contents: dict[str, bytes] = CONTENT) -> tuple[Path, Path]:
    """The files of ``REPOSITORY`` copied beside each other, with no manifest, as on an offline host."""
    root = tmp_path / SLUG
    write_model(root, *contents, contents=contents)
    return tmp_path, root


def pin(monkeypatch, revision: str = "1" * 40, digests: dict[str, str] = DIGESTS) -> str:
    """``REPOSITORY`` among the supported models, pinned to ``digests``."""
    monkeypatch.setitem(PINNED_REVISIONS, REPOSITORY, revision)
    monkeypatch.setitem(PINNED_SHA256, REPOSITORY, {name: digests[name] for name in (ONNX_FILE, TOKENIZER_FILE)})
    return revision


class FakeHub:
    """The download from Hugging Face (the one remote call): writes the file where the real one does and notes the request.

    ``contents`` are the files of the repository, and ``failure`` is raised for ``only`` (every file when that is None).
    """

    def __init__(self, monkeypatch, failure=None, *, only=None, contents=CONTENT):
        self.requests, self.failure, self.only, self.contents = [], failure, only, contents
        monkeypatch.setattr(tensorrt_model, "hf_hub_download", self)

    def __call__(self, **request):
        self.requests.append(request)
        if self.failure is not None and self.only in (None, request["filename"]):
            raise self.failure
        write_model(request["local_dir"], request["filename"], contents=self.contents)
