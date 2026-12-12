# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The CPU fp32 reference of a model: what the GPU engine of the model matrix is held to.

ONNX Runtime runs the ONNX file of the model on the CPU in fp32, with the tokenizer of the model
(``tokenizer.json``, the ``tokenizers`` library) and the pooling, prefixes and window of the
model's profile, one text at a time. Nothing here is the application's code: the pooling, the
pair truncation and the logit layout are written again from what the models define, so that a
mistake in the engine path (a pooling that reads the wrong position, a prefix that is not
written, a window that is not applied, an inverted logit) shows as a difference and is not
copied into the reference.

``scripts/record_model_fixture.py`` records the answers into
``tests/fixtures/models/<slug>.json``; the matrix tests only read those files, so ONNX Runtime
is a development dependency and never runs in a test.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]  # ships no type information
from tokenizers import Tokenizer

KNOWN_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
# How the tokenizers library begins the bare Exception it raises when the query of a pair cannot
# be cut enough because the document alone fills the window
TRUNCATION_REFUSAL = "Truncation error"
# What the tokenizer files of the BERT family (WordPiece) and of RoBERTa and XLM-RoBERTa
# (SentencePiece) call their pad token
PAD_TOKENS = ("[PAD]", "<pad>")
HIDDEN_OUTPUT = "last_hidden_state"


class UnsupportedModelError(Exception):
    """A model the reference cannot run as defined (an input or a layout it does not know)."""


class OnnxModel:
    """An ONNX file run on the CPU, one row at a time, fed with the inputs its graph declares."""

    def __init__(self, onnx_path: Path) -> None:
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inputs = {entry.name: entry.type for entry in self.session.get_inputs()}
        unknown = sorted(set(self.inputs) - set(KNOWN_INPUTS))
        if unknown:
            raise UnsupportedModelError(f"the reference does not feed these inputs: {unknown}")
        outputs = [entry.name for entry in self.session.get_outputs()]
        self.output = HIDDEN_OUTPUT if HIDDEN_OUTPUT in outputs else outputs[0]

    def run(self, encoding: Any) -> np.ndarray:
        """The output of the graph for one encoded text or pair, without the batch axis."""
        columns = {
            "input_ids": encoding.ids,
            "attention_mask": encoding.attention_mask,
            "token_type_ids": encoding.type_ids,
        }
        feed = {
            name: np.array([columns[name]], dtype=np.int32 if "int32" in kind else np.int64)
            for name, kind in self.inputs.items()
        }
        (result,) = self.session.run([self.output], feed)
        first: np.ndarray = np.asarray(result)[0]
        return first


def read_tokenizer(path: Path, window: int, strategy: str = "longest_first") -> Tokenizer:
    """The tokenizer of the model, cutting a text (or a pair, by ``strategy``) to ``window``
    tokens, without padding."""
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.enable_truncation(max_length=window, strategy=strategy)
    tokenizer.no_padding()
    return tokenizer


def pool(hidden: np.ndarray, mask_row: list[int], pooling: str, normalize: bool) -> np.ndarray:
    """One vector from the hidden states of a text: the first token (``cls``) or the mean over the
    tokens the attention mask keeps (``mean``), scaled to length 1 when the model normalises."""
    if pooling == "cls":
        pooled = hidden[0]
    else:
        mask = np.array(mask_row, dtype=np.float64)[:, None]
        pooled = (hidden * mask).sum(axis=0) / mask.sum()
    vector: np.ndarray = pooled / np.linalg.norm(pooled) if normalize else pooled
    return vector


def cut(pooled: np.ndarray, width: int, layer_norm_first: bool) -> np.ndarray:
    """The first ``width`` components of a pooled vector, scaled to length 1: a Matryoshka model
    is cut like this, after the layer norm without weights (torch's ``layer_norm``, 1e-5) when
    its card asks for one (nomic-embed-text-v1.5)."""
    if layer_norm_first:
        centred = pooled - pooled.mean()
        pooled = centred / np.sqrt(centred.var() + 1e-5)
    head: np.ndarray = pooled[:width]
    unit: np.ndarray = head / np.linalg.norm(head)
    return unit


def pick_score(logits: np.ndarray, layout: str) -> float:
    """The relevance score in the logits of a pair: the only one (``single``), or the second of
    (not relevant, relevant) (``pair``)."""
    flat = logits.reshape(-1)
    return float(flat[1] if layout == "pair" else flat[0])


class EmbedderReference:
    """The vector of a text as the profile defines it: the prefix, the window, the pooling and
    the normalisation."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, profile: Any) -> None:
        self.profile = profile
        self.model = OnnxModel(onnx_path)
        self.tokenizer = read_tokenizer(tokenizer_path, profile.window)

    def vector(self, text: str, prefix: str, width: int | None = None) -> list[float]:
        """The vector of ``prefix + text``, cut to ``width`` when that is below the native one."""
        encoding = self.tokenizer.encode(prefix + text)
        hidden = self.model.run(encoding).astype(np.float64)  # tokens by width
        profile = self.profile
        if width is not None and width < hidden.shape[1]:
            pooled = pool(hidden, encoding.attention_mask, profile.pooling, normalize=False)
            first = getattr(profile, "truncation_layer_norm", False)
            return [float(value) for value in cut(pooled, width, first)]
        pooled = pool(hidden, encoding.attention_mask, profile.pooling, profile.normalize)
        return [float(value) for value in pooled]


class RerankerReference:
    """The relevance score of a (query, document) pair: the query side gives way, and the
    layout of the logits says which one is the score."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, profile: Any) -> None:
        self.profile = profile
        self.model = OnnxModel(onnx_path)
        self.tokenizer = read_tokenizer(tokenizer_path, profile.window, "only_first")
        self.whole_pair_tokenizer = read_tokenizer(tokenizer_path, profile.window)

    def score(self, query: str, document: str) -> float:
        try:
            encoding = self.tokenizer.encode(query, document)
        except Exception as exc:  # tokenizers raises a bare Exception, told apart by its text
            if not str(exc).startswith(TRUNCATION_REFUSAL):
                raise
            encoding = self.whole_pair_tokenizer.encode(query, document)  # document fills it
        return pick_score(self.model.run(encoding), self.profile.logits)


def graph_inputs(onnx_path: Path) -> list[str]:
    """The inputs the ONNX graph declares, the ones a BERT model reads first."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = [entry.name for entry in session.get_inputs()]
    return sorted(names, key=lambda name: KNOWN_INPUTS.index(name) if name in KNOWN_INPUTS else 9)


def pad_token_of(path: Path, tokenizer: Tokenizer) -> str:
    """The name of the pad token: the padding setting of the tokenizer file, else the first of
    the names the families give it that the file defines."""
    document = json.loads(path.read_text(encoding="utf-8"))
    padding = document.get("padding") or {}
    if padding.get("pad_token"):
        return str(padding["pad_token"])
    named = [entry["content"] for entry in document.get("added_tokens", [])]
    names = [n for n in PAD_TOKENS if n in named or tokenizer.token_to_id(n) is not None]
    if not names:
        raise UnsupportedModelError(f"the tokenizer in {path} has no pad token ({PAD_TOKENS})")
    return names[0]


def tokenizer_facts(path: Path) -> dict[str, Any]:
    """The pad token and the tokens the tokenizer adds around a text and a pair, measured on
    real encodings (not read from ``num_special_tokens_to_add``, which the application asks)."""
    tokenizer = Tokenizer.from_file(str(path))
    pad = pad_token_of(path, tokenizer)
    tokenizer.no_padding()  # a file may pad to a fixed length (128) and cut at it: both would hide the tokens
    tokenizer.no_truncation()
    sample = "hello world"
    single = tokenizer.encode(sample).ids
    pair = tokenizer.encode(sample, "good bye").ids
    bare_single = tokenizer.encode(sample, add_special_tokens=False).ids
    bare_pair = tokenizer.encode(sample, "good bye", add_special_tokens=False).ids
    return {
        "pad_token": pad,
        "pad_id": tokenizer.token_to_id(pad),
        "single_special_tokens": len(single) - len(bare_single),
        "pair_special_tokens": len(pair) - len(bare_pair),
    }
