# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A small real ONNX embedder whose outputs are the ones a test asks for, for the tests of models with several outputs.

The graph is written as protobuf by hand like the toy rerankers (``tests/reranker_logits_support.py``, whose helpers it uses)
and TensorRT builds and runs it like any model. It reads ``input_ids`` and ``attention_mask`` (no ``token_type_ids``, as a
DistilBERT or XLM-RoBERTa graph does) and puts out, for a token that has id ``i`` and mask ``m``, the hidden state
``i * WEIGHTS + m * OFFSET`` (``WIDTH`` numbers). An output is one of three kinds:

* ``tokens``: that hidden state of every token, shape ``(batch, tokens, WIDTH)``
* ``negated``: the same with the sign changed, so that a test can tell which of two token outputs was read
* ``pooled``: the sum of the hidden states of a text, shape ``(batch, WIDTH)``, which is no hidden state of tokens
"""
import shutil
import struct
from pathlib import Path

from app.repositories.embeddings.tensorrt_model import model_slug
from tests.reranker_logits_support import (
    FLOAT,
    INT64,
    OPSET,
    _blob,
    _node,
    _tensor,
    _text,
    _uint,
    _value_info,
)

WIDTH = 4
WEIGHTS = (1e-3, 2e-3, -1e-3, 5e-4)
OFFSET = (1.0, -0.5, 0.25, 2.0)
KINDS = ("tokens", "negated", "pooled")


def _output(name: str, kind: str) -> tuple[bytes, bytes]:
    """The node that makes the output ``name`` of ``kind`` from the hidden states, and its description."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    node = {
        "tokens": _node("Identity", ["states"], [name]),
        "negated": _node("Neg", ["states"], [name]),
        "pooled": _node("ReduceSum", ["states", "token_axis"], [name], keepdims=0),
    }[kind]
    dims = ("batch", WIDTH) if kind == "pooled" else ("batch", "tokens", WIDTH)
    return node, _value_info(name, FLOAT, dims)


def toy_embedder_onnx(outputs: tuple[tuple[str, str], ...]) -> bytes:
    """The bytes of the ONNX embedder that puts out each ``(name, kind)`` of ``outputs``, in that order."""
    nodes = [
        _node("Cast", ["input_ids"], ["ids"], to=FLOAT),
        _node("Cast", ["attention_mask"], ["mask"], to=FLOAT),
        _node("Unsqueeze", ["ids", "last_axis"], ["ids_column"]),
        _node("Unsqueeze", ["mask", "last_axis"], ["mask_column"]),
        _node("Mul", ["ids_column", "weights"], ["scaled"]),
        _node("Mul", ["mask_column", "offset"], ["shifted"]),
        _node("Add", ["scaled", "shifted"], ["states"]),
    ]
    made = [_output(name, kind) for name, kind in outputs]
    nodes += [node for node, _ in made]
    infos = [info for _, info in made]
    initializers = [
        _tensor("weights", FLOAT, (1, 1, WIDTH), struct.pack(f"<{WIDTH}f", *WEIGHTS)),
        _tensor("offset", FLOAT, (1, 1, WIDTH), struct.pack(f"<{WIDTH}f", *OFFSET)),
        _tensor("last_axis", INT64, (1,), struct.pack("<q", 2)),
        _tensor("token_axis", INT64, (1,), struct.pack("<q", 1)),
    ]
    inputs = [_value_info(name, INT64, ("batch", "tokens")) for name in ("input_ids", "attention_mask")]
    graph = b"".join(
        [_blob(1, node) for node in nodes] + [_text(2, "toy_embedder")]
        + [_blob(5, tensor) for tensor in initializers]
        + [_blob(11, value) for value in inputs] + [_blob(12, info) for info in infos],
    )
    return _uint(1, 8) + _text(2, "toy") + _blob(7, graph) + _blob(8, _uint(2, OPSET))


def place_toy_embedder(
    model_dir: Path, repository: str, outputs: tuple[tuple[str, str], ...], tokenizer: Path,
) -> Path:
    """Put the model into ``model_dir`` as a fetched one is (``onnx/model.onnx`` and ``tokenizer.json`` under the
    directory of ``repository``) and return that directory."""
    root = model_dir / model_slug(repository, "EMBEDDING_MODEL")
    (root / "onnx").mkdir(parents=True)
    (root / "onnx" / "model.onnx").write_bytes(toy_embedder_onnx(outputs))
    shutil.copy(tokenizer, root / "tokenizer.json")
    return root
