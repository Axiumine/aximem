# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Small real ONNX rerankers whose output has the layout a test asks for, for the logits tests.

No cross-encoder with two logits a pair is published as an fp32 ``onnx/model.onnx`` with a
``tokenizer.json`` that is small enough to keep in a test cache, and the ``onnx`` package is not part of the
environment. The graphs here are written as protobuf by hand (the wire format is a few lines) and TensorRT
builds and runs them like any model: the server cannot tell them from a downloaded one, which is placed in a
model directory the way an offline host does it.

The graph counts the tokens of a pair that are one chosen word (``relevant_id``), so a pair that holds the word
is relevant and one without it is not, whatever the query says. ``relevant`` is -4 with no hit, 4 with one and
12 with two; the layouts differ only in what is put out:

* ``single``: ``relevant``, shape ``(batch, 1)``
* ``vector``: ``relevant``, shape ``(batch,)``
* ``pair``: ``(not relevant, relevant)`` = ``(-relevant, relevant)``, shape ``(batch, 2)``; reading the first
  column puts the pairs in the opposite order
* ``three``: ``(-relevant, relevant, relevant)``, shape ``(batch, 3)``
* ``tokens``: a score for each token, shape ``(batch, tokens)``: a model that has no classification head

With ``step`` the weight that sets the score of a hit lives in ``onnx/model.onnx_data`` (external data), as the
weights of a large model do: the score of a pair is then ``hits * step - 4``, and the engine depends on that file.
"""
import shutil
import struct
from pathlib import Path

from app.repositories.embeddings.tensorrt_model import (
    DATA_LOCATION,
    ONNX_DATA_FILE,
    model_slug,
)

LAYOUTS = ("single", "vector", "pair", "three", "tokens")
FLOAT, INT64 = 1, 7  # TensorProto.DataType
OPSET = 17
HIT_SCORE, MISS_SCORE = 4.0, -4.0


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _uint(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def _blob(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _text(number: int, value: str) -> bytes:
    return _blob(number, value.encode())


def _tensor(name: str, data_type: int, dims: tuple[int, ...], raw: bytes) -> bytes:
    shape = b"".join(_uint(1, dim) for dim in dims)
    return shape + _uint(2, data_type) + _text(8, name) + _blob(9, raw)


def _external_tensor(name: str, data_type: int, dims: tuple[int, ...], length: int) -> bytes:
    """A tensor whose bytes are the first ``length`` ones of ``DATA_LOCATION``: the entries of its external data
    (13), then its data location (14), EXTERNAL."""
    entries = {"location": DATA_LOCATION, "offset": "0", "length": str(length)}
    external = b"".join(_blob(13, _text(1, key) + _text(2, value)) for key, value in entries.items())
    return b"".join(_uint(1, dim) for dim in dims) + _uint(2, data_type) + _text(8, name) + external + _uint(14, 1)


def _node(op: str, inputs: list[str], outputs: list[str], **attributes: int) -> bytes:
    # an attribute of type INT (2) is name (1), i (3) and type (20)
    attrs = b"".join(_blob(5, _text(1, name) + _uint(3, value) + _uint(20, 2)) for name, value in attributes.items())
    ins = b"".join(_text(1, name) for name in inputs)
    return ins + b"".join(_text(2, name) for name in outputs) + _text(4, op) + attrs


def _value_info(name: str, elem_type: int, dims: tuple[int | str, ...]) -> bytes:
    sized = (_uint(1, dim) if isinstance(dim, int) else _text(2, dim) for dim in dims)
    shape = b"".join(_blob(1, dim) for dim in sized)
    return _text(1, name) + _blob(2, _blob(1, _uint(1, elem_type) + _blob(2, shape)))


def _constant(name: str, value: float) -> bytes:
    return _tensor(name, FLOAT, (), struct.pack("<f", value))


def toy_reranker_onnx(layout: str, relevant_id: int, *, external_step: bool = False) -> bytes:
    """The bytes of an ONNX reranker that puts out ``layout`` and finds ``relevant_id`` relevant. With
    ``external_step`` the score of a hit is read from the data file instead of being written in the graph."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
    nodes = [
        _node("Cast", ["input_ids"], ["ids"], to=FLOAT),
        _node("Equal", ["ids", "word"], ["is_word"]),
        _node("Cast", ["is_word"], ["hit"], to=FLOAT),
        _node("Cast", ["attention_mask"], ["mask"], to=FLOAT),
        _node("Mul", ["hit", "mask"], ["hits"]),
        _node("ReduceSum", ["hits", "token_axis"], ["count"], keepdims=1),
        _node("Mul", ["count", "step"], ["scaled"]),
        _node("Add", ["scaled", "floor"], ["relevant"]),
        _node("Neg", ["relevant"], ["irrelevant"]),
    ]
    output, dims = {
        "single": ("relevant", ("batch", 1)),
        "vector": ("scores", ("batch",)),
        "pair": ("logits", ("batch", 2)),
        "three": ("logits", ("batch", 3)),
        "tokens": ("hits", ("batch", "tokens")),
    }[layout]
    if layout == "vector":
        nodes.append(_node("Squeeze", ["relevant", "token_axis"], [output]))
    if layout in ("pair", "three"):
        columns = ["irrelevant", "relevant", "relevant"][: dims[1]]
        nodes.append(_node("Concat", columns, [output], axis=1))
    initializers = [
        _constant("word", float(relevant_id)),
        _external_tensor("step", FLOAT, (), 4) if external_step else _constant("step", HIT_SCORE - MISS_SCORE),
        _constant("floor", MISS_SCORE),
        _tensor("token_axis", INT64, (1,), struct.pack("<q", 1)),
    ]
    inputs = [_value_info(name, INT64, ("batch", "tokens")) for name in ("input_ids", "attention_mask")]
    graph = b"".join(
        [_blob(1, node) for node in nodes] + [_text(2, "toy_reranker")]
        + [_blob(5, tensor) for tensor in initializers]
        + [_blob(11, value) for value in inputs] + [_blob(12, _value_info(output, FLOAT, dims))],
    )
    return _uint(1, 8) + _text(2, "toy") + _blob(7, graph) + _blob(8, _uint(2, OPSET))


def place_toy_model(
    model_dir: Path, repository: str, layout: str, tokenizer: Path, relevant_id: int, *, step: float | None = None,
) -> Path:
    """Put the model of ``layout`` into ``model_dir`` as a fetched model is: ``onnx/model.onnx`` and
    ``tokenizer.json`` under the directory of ``repository``, and with a ``step`` the weight of a hit in
    ``onnx/model.onnx_data`` (the score of a pair is then ``hits * step - 4``). Returns that directory."""
    root = model_dir / model_slug(repository, "RERANKING_MODEL")
    (root / "onnx").mkdir(parents=True)
    (root / "onnx" / "model.onnx").write_bytes(toy_reranker_onnx(layout, relevant_id, external_step=step is not None))
    if step is not None:
        (root / ONNX_DATA_FILE).write_bytes(struct.pack("<f", step))
    shutil.copy(tokenizer, root / "tokenizer.json")
    return root
