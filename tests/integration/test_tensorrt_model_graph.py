# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The files that hold the weights of a model outside its ONNX file: where in a graph they are named, and what is refused in one.

The graphs are written byte by byte (``tests/onnx_support.py``), so every field that the walk follows or steps over is a case.
"""
import pytest

from app.repositories.embeddings import tensorrt_model
from app.repositories.embeddings.tensorrt_model import external_data_locations
from tests.onnx_support import (
    attribute,
    entry,
    field,
    fixed32_field,
    fixed64_field,
    graph,
    model,
    node,
    number_field,
    onnx_bytes,
    tensor,
    varint,
)


def onnx_file(directory, content):
    path = directory / "model.onnx"
    path.write_bytes(content)
    return path


def nested(levels, inside):
    """``inside`` (a graph) as the body of ``levels`` graphs, each one in an attribute of a node of the one around it."""
    for _ in range(levels):
        inside = graph(nodes=(node(attribute(6, inside)),))
    return inside


LOCATION = "model.onnx_data"
WEIGHTS = tensor(LOCATION)


@pytest.mark.parametrize(
    ("content", "locations"),
    [
        (onnx_bytes(), set()),
        (onnx_bytes(LOCATION), {LOCATION}),
        (model(graph(initializers=(tensor("a.bin"), tensor("b.bin")))), {"a.bin", "b.bin"}),
        (model(graph(initializers=(tensor("a.bin"), tensor("a.bin")))), {"a.bin"}),
        (model(graph(initializers=(tensor("a.bin", "b.bin"),))), {"a.bin", "b.bin"}),
        (model(graph(nodes=(node(attribute(5, WEIGHTS)),))), {LOCATION}),
        (model(graph(nodes=(node(attribute(10, WEIGHTS)),))), {LOCATION}),
        (model(graph(nodes=(node(attribute(6, graph(initializers=(WEIGHTS,)))),))), {LOCATION}),
        (model(graph(nodes=(node(attribute(11, graph(initializers=(WEIGHTS,)))),))), {LOCATION}),
        (model(graph(sparse=(field(1, tensor("v.bin")) + field(2, tensor("i.bin")),))), {"v.bin", "i.bin"}),
        (model(graph(nodes=(node(attribute(22, field(1, tensor("v.bin")) + field(2, tensor("i.bin")))),))), {"v.bin", "i.bin"}),
        (model(graph(nodes=(node(attribute(23, field(1, tensor("v.bin")))),))), {"v.bin"}),
        (model(graph(), functions=(field(7, node(attribute(5, tensor("f.bin")))),)), {"f.bin"}),
        (model(graph(), functions=(field(11, attribute(5, tensor("d.bin"))),)), {"d.bin"}),
        (model(graph(initializers=(tensor("a.bin"),)), functions=(field(7, node(attribute(5, tensor("f.bin")))),)), {"a.bin", "f.bin"}),
    ],
    ids=[
        "no external data", "an initializer", "two files", "one file twice", "one tensor in two files", "the tensor of a constant",
        "a list of tensors in an attribute", "a graph in an attribute", "a list of graphs in an attribute",
        "a sparse initializer", "a sparse tensor in an attribute", "a list of sparse tensors in an attribute",
        "a node of a function", "an attribute of a function", "the graph and a function",
    ],
)
def test_the_files_that_hold_weights_are_found_wherever_the_graph_keeps_a_tensor(tmp_path, content, locations):
    assert external_data_locations(onnx_file(tmp_path, content)) == locations


def test_a_graph_nested_ten_deep_is_walked_to_its_end_and_one_nested_deeper_is_refused(tmp_path):
    """The tensor of the first one is the 32nd message below the model, the last that is read."""
    assert external_data_locations(onnx_file(tmp_path, model(nested(10, graph(initializers=(WEIGHTS,)))))) == {LOCATION}
    function = field(7, node(attribute(6, nested(9, graph(nodes=(node(attribute(5, WEIGHTS)),))))))  # an attribute is the 33rd

    with pytest.raises(ValueError, match=r"^the graphs are nested too deeply$"):
        external_data_locations(onnx_file(tmp_path, model(graph(), functions=(function,))))


@pytest.mark.parametrize(
    "content",
    [
        model(graph(initializers=(tensor(),)) + field(13, entry("location", LOCATION))),
        model(graph(initializers=(tensor(extra=field(13, entry("offset", LOCATION)) + field(13, entry("key", LOCATION))),))),
        model(graph(initializers=(tensor(extra=field(14, entry("location", LOCATION))),))),
        model(graph(initializers=(tensor(extra=field(13, field(2, LOCATION))),))),
        model(graph(), metadata=(entry("location", LOCATION),), after=field(30, field(13, entry("location", LOCATION)))),
        model(graph(nodes=(field(7, field(13, entry("location", LOCATION))),))),
    ],
    ids=[
        "a location in a field of a graph that is not a tensor", "other keys",
        "a field of a tensor that is not external data", "a value with no key",
        "the metadata of the model and fields it does not read", "a field of a node that is not an attribute",
    ],
)
def test_a_location_that_no_tensor_reads_its_weights_from_is_not_one(tmp_path, content):
    assert external_data_locations(onnx_file(tmp_path, content)) == set()


def test_a_value_may_come_before_its_key_and_a_location_with_no_value_is_the_empty_path(tmp_path):
    first = model(graph(initializers=(tensor(extra=field(13, field(2, LOCATION) + field(1, "location"))),)))
    empty = model(graph(initializers=(tensor(extra=field(13, field(1, "location"))),)))

    assert external_data_locations(onnx_file(tmp_path, first)) == {LOCATION}
    assert external_data_locations(onnx_file(tmp_path, empty)) == {""}


def test_fields_that_hold_no_bytes_and_numbers_written_in_more_bytes_than_needed_are_stepped_over(tmp_path):
    ahead = fixed32_field(40) + fixed64_field(41) + number_field(42, 2**63) + field(43, "text", width=4)
    content = model(
        graph(initializers=(tensor(LOCATION, extra=ahead),)), after=ahead + number_field(44, 2**64 - 1),
    )

    assert external_data_locations(onnx_file(tmp_path, ahead + content)) == {LOCATION}


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"", "cannot mmap an empty file"),
        (b"the onnx export", "a field has the wire type 4, which ONNX does not use"),
        (varint(1 << 3 | 3), "a field has the wire type 3, which ONNX does not use"),
        (varint(1 << 3 | 6), "a field has the wire type 6, which ONNX does not use"),
        (varint(1 << 3 | 7), "a field has the wire type 7, which ONNX does not use"),
        (varint(7 << 3 | 2), "the file ends inside a number"),
        (varint(7 << 3 | 2) + b"\x80", "the file ends inside a number"),
        (b"\x08" + b"\xff" * 10 + b"\x01", "a number is longer than 64 bits"),
        (field(7, b"x" * 10)[:-1], "a field runs past the end of the message that holds it"),
        (varint(20 << 3 | 5) + b"\x00" * 3, "a field runs past the end of the message that holds it"),
        (varint(20 << 3 | 1) + b"\x00" * 7, "a field runs past the end of the message that holds it"),
        (field(7, field(5, b"abcdef")[:-3]) + field(30, b"enough bytes after the end of the graph"), "a field runs past the end"),
    ],
    ids=[
        "an empty file", "text", "a group start", "wire type 6", "wire type 7", "a field with no number", "a number cut off",
        "a number of 11 bytes", "a message cut off", "a fixed32 cut off", "a fixed64 cut off", "a field past the end of its message",
    ],
)
def test_a_file_that_is_not_an_onnx_file_is_refused_with_the_reason(tmp_path, content, reason):
    with pytest.raises(ValueError, match=f"^{reason}"):
        external_data_locations(onnx_file(tmp_path, content))


def test_a_number_of_ten_bytes_is_a_number(tmp_path):
    assert external_data_locations(onnx_file(tmp_path, b"\x08" + b"\xff" * 9 + b"\x01" + onnx_bytes())) == set()


def test_a_path_that_is_not_text_is_refused(tmp_path):
    content = model(graph(initializers=(tensor(extra=field(13, field(1, "location") + field(2, b"\xff\xfe"))),)))

    with pytest.raises(UnicodeDecodeError):
        external_data_locations(onnx_file(tmp_path, content))


def test_a_file_that_is_not_there_is_an_os_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        external_data_locations(tmp_path / "model.onnx")




@pytest.mark.parametrize(
    ("buffer", "start", "value", "after"),
    [
        (b"\x05", 0, 5, 1),
        (b"\x7f", 0, 127, 1),
        (b"\xac\x02", 0, 300, 2),
        (b"\x00\x80\x01\x09", 1, 128, 3),
        (b"\xff" * 9 + b"\x01", 0, 2**64 - 1, 10),
    ],
)
def test_a_number_is_read_seven_bits_at_a_time_and_the_position_after_it_is_returned(buffer, start, value, after):
    assert tensorrt_model._varint(buffer, start) == (value, after)


@pytest.mark.parametrize(
    ("wire", "buffer", "position", "span"),
    [
        (2, varint(3) + b"abc", 0, (1, 4)),
        (2, b"xx" + varint(300) + b"y" * 300, 2, (4, 304)),
        (0, varint(300) + b"tail", 0, (0, 2)),
        (0, b"x" + varint(5), 1, (1, 2)),
        (1, b"x" + b"\x00" * 8 + b"y", 1, (1, 9)),
        (5, b"x" + b"\x00" * 4 + b"y", 1, (1, 5)),
    ],
    ids=["bytes", "bytes after a longer length", "a number", "a number after another field", "eight bytes", "four bytes"],
)
def test_a_field_is_stepped_over_by_the_size_its_wire_type_gives(wire, buffer, position, span):
    assert tensorrt_model._field_span(buffer, wire, position) == span


@pytest.mark.parametrize("wire", [3, 4, 6, 7])
def test_a_wire_type_that_onnx_does_not_use_has_no_span(wire):
    with pytest.raises(ValueError, match=f"^a field has the wire type {wire}, which ONNX does not use$"):
        tensorrt_model._field_span(b"\x00" * 20, wire, 0)
