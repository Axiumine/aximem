# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A few lines of protobuf, enough to write the ONNX files that the model tests need.

Only the structure of a model is written (its graph, nodes, tensors and the paths of external data),
never weights. The field numbers are the ones of ``onnx.proto``: ModelProto.graph is 7 and its
functions 25, GraphProto has node 1, initializer 5 and sparse_initializer 15, NodeProto.attribute is 5,
AttributeProto has t 5, g 6, tensors 10, graphs 11, sparse_tensor 22 and sparse_tensors 23,
SparseTensorProto has values 1 and indices 2, FunctionProto has node 7 and attribute_proto 11, and
TensorProto.external_data is 13 (an entry has the key as 1 and the value as 2).
"""
import struct


def varint(value: int, *, width: int = 0) -> bytes:
    """``value`` as a protobuf number; ``width`` pads it with continuation bytes up to that many bytes."""
    out = bytearray()
    while True:
        low, value = value & 0x7F, value >> 7
        out.append(low | (0x80 if value else 0))
        if not value:
            break
    while len(out) < width:
        out[-1] |= 0x80
        out.append(0)
    return bytes(out)


def number_field(number: int, value: int) -> bytes:
    return varint(number << 3) + varint(value)


def fixed32_field(number: int) -> bytes:
    return varint(number << 3 | 5) + struct.pack("<f", 1.5)


def fixed64_field(number: int) -> bytes:
    return varint(number << 3 | 1) + struct.pack("<d", 1.5)


def field(number: int, payload: bytes | str, *, width: int = 0) -> bytes:
    """A length-delimited field: a string or a message."""
    data = payload.encode() if isinstance(payload, str) else payload
    return varint(number << 3 | 2) + varint(len(data), width=width) + data


def entry(key: str, value: str) -> bytes:
    return field(1, key) + field(2, value)


def tensor(
    *locations: str, raw: bytes = b"", extra: bytes = b"", dims: tuple[int, ...] = (64,), length: int = 256,
) -> bytes:
    """A TensorProto of fp32 weights that keeps them in each of ``locations`` (none: in ``raw``)."""
    body = b"".join(number_field(1, size) for size in dims) + number_field(2, 1) + field(8, "w") + extra
    if raw:
        body += field(9, raw)
    for location in locations:
        body += field(13, entry("location", location))
    if locations:
        body += field(13, entry("offset", "0")) + field(13, entry("length", str(length)))
        body += number_field(14, 1)
    return body


def value_info(name: str) -> bytes:
    """A ValueInfoProto: a float tensor of two dimensions that are not fixed."""
    dimensions = b"".join(field(1, field(2, f"{name}_{axis}")) for axis in ("rows", "columns"))
    return field(1, name) + field(2, field(1, number_field(1, 1) + field(2, dimensions)))


def graph(
    *,
    nodes: tuple[bytes, ...] = (),
    initializers: tuple[bytes, ...] = (),
    sparse: tuple[bytes, ...] = (),
    inputs: tuple[bytes, ...] = (),
    outputs: tuple[bytes, ...] = (),
) -> bytes:
    body = field(2, "g")
    body += b"".join(field(11, one) for one in inputs) + b"".join(field(12, one) for one in outputs)
    body += b"".join(field(1, node) for node in nodes)
    body += b"".join(field(5, one) for one in initializers)
    body += b"".join(field(15, one) for one in sparse)
    return body


def node(*attributes: bytes, op: str = "Op", reads: tuple[str, ...] = (), writes: tuple[str, ...] = ()) -> bytes:
    body = b"".join(field(1, name) for name in reads) + b"".join(field(2, name) for name in writes)
    return body + field(4, op) + b"".join(field(5, attribute) for attribute in attributes)


def attribute(number: int, payload: bytes) -> bytes:
    """An AttributeProto that holds ``payload`` in field ``number`` (``t``, ``g``, ``tensors``, ...)."""
    return field(1, "a") + field(number, payload)


def model(
    inside: bytes = b"", *, functions: tuple[bytes, ...] = (), metadata: tuple[bytes, ...] = (), after: bytes = b"",
) -> bytes:
    """A ModelProto with ``inside`` as its graph."""
    body = number_field(1, 8) + field(2, "tests") + field(7, inside) + field(8, number_field(2, 17))
    body += b"".join(field(25, function) for function in functions)
    body += b"".join(field(14, one) for one in metadata)
    return body + after


def onnx_bytes(*locations: str, raw: bytes = b"stand-in weights") -> bytes:
    """A model with one initializer that keeps its weights in each of ``locations`` (none: inside the file)."""
    return model(graph(initializers=(tensor(*locations, raw=b"" if locations else raw),)))


def scaling_model(location: str) -> bytes:
    """A model that TensorRT builds: ``y = x * w`` for a 2-D ``x``, with the one weight ``w`` in ``location``."""
    weight = tensor(location, dims=(1, 1), length=4)
    return model(
        graph(
            nodes=(node(op="Mul", reads=("x", "w"), writes=("y",)),),
            initializers=(weight,),
            inputs=(value_info("x"),),
            outputs=(value_info("y"),),
        ),
    )
