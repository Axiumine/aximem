# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""What the server knows about one model: how it pools, what it reads, what precedes a text.

A ``ModelProfile`` lives in the adapter layer, so no service sees a prefix or a pooling mode.
Today's values are the ones of the BGE models the server shipped with (CLS pooling, normalised
vectors, no prefix, a window of 512, one logit for a reranker): ``supported_models.profile_for``
returns them for any repository that the table of supported models does not list, so a profile
changes nothing until a model of the table asks for something else.
"""
from dataclasses import dataclass

POOLING_CHOICES = ("cls", "mean")
LOGITS_CHOICES = ("single", "pair")
# The inputs a BERT model reads; a model whose graph has others says so in its profile
DEFAULT_INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")
# The position limit of the BERT-style models the server shipped with, which is also the cap that
# keeps today's GPU memory
DEFAULT_WINDOW = 512
SMALLEST_WINDOW = 8


@dataclass(frozen=True)
class ModelProfile:
    """The facts about one model that the code must not guess.

    ``pooling`` and ``normalize`` say how an embedder's token vectors become one vector.
    ``query_prefix`` and ``document_prefix`` are written before a search query and before a stored
    text. ``input_names`` are the inputs of the ONNX graph and ``window`` is the most tokens the
    model reads. ``native_dims`` is the width of its vector (None until the model has been read)
    and ``matryoshka_dims`` the narrower widths it may be cut to. ``logits`` is the layout of a
    reranker's output (``single``: one score, ``pair``: not relevant and relevant) and
    ``external_data`` is True for a model whose weights are in a second file (``model.onnx_data``).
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

    def __post_init__(self) -> None:
        if self.pooling not in POOLING_CHOICES:
            raise ValueError(f"pooling must be one of {', '.join(POOLING_CHOICES)}")
        if self.logits not in LOGITS_CHOICES:
            raise ValueError(f"logits must be one of {', '.join(LOGITS_CHOICES)}")
        if self.window < SMALLEST_WINDOW:
            raise ValueError(f"window must be at least {SMALLEST_WINDOW} tokens")
