# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The small metadata files of real model repositories, as their authors published them (the values a profile reads).

A test writes them into a directory of its own to give a model the files it would have if the repository's
sentence-transformers files had been fetched next to the ONNX file (a mirror such as ``Xenova/...`` has none).
"""
import json
from pathlib import Path

PIPELINE = [
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
]
PIPELINE_WITHOUT_NORMALIZE = PIPELINE[:2]
CLS = {"word_embedding_dimension": 384, "pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False,
       "pooling_mode_max_tokens": False, "pooling_mode_mean_sqrt_len_tokens": False}
MEAN = {**CLS, "pooling_mode_cls_token": False, "pooling_mode_mean_tokens": True}
BGE_FILES = {
    "config.json": {"model_type": "bert", "max_position_embeddings": 512, "hidden_size": 384},
    "tokenizer_config.json": {"model_max_length": 512},
    "modules.json": PIPELINE,
    "1_Pooling/config.json": CLS,
    "config_sentence_transformers.json": {"__version__": {"sentence_transformers": "2.2.2"}},
    "sentence_bert_config.json": {"max_seq_length": 512, "do_lower_case": True},
}
E5 = "intfloat/e5-small-v2"
E5_FILES = {  # the repository has no config_sentence_transformers.json: its prefixes are on its card only
    **{name: value for name, value in BGE_FILES.items() if name != "config_sentence_transformers.json"},
    "1_Pooling/config.json": MEAN,
    "sentence_bert_config.json": {"max_seq_length": 512},
}
NOMIC = "nomic-ai/nomic-embed-text-v1.5"
NOMIC_FILES = {
    "config.json": {"model_type": "nomic_bert", "max_position_embeddings": 2048, "n_embd": 768},
    "tokenizer_config.json": {"model_max_length": 8192},
    "modules.json": PIPELINE_WITHOUT_NORMALIZE,
    "1_Pooling/config.json": {**MEAN, "word_embedding_dimension": 768, "pooling_mode_lasttoken": False},
    "config_sentence_transformers.json": {"__version__": {"sentence_transformers": "2.4.0.dev0"}},
    "sentence_bert_config.json": {"max_seq_length": 8192},
}
DISTIL = "sentence-transformers/multi-qa-distilbert-cos-v1"  # a DistilBERT model: no token_type_ids
DISTIL_FILES = {
    "config.json": {"model_type": "distilbert", "max_position_embeddings": 512, "dim": 768},
    "tokenizer_config.json": {"model_max_length": 512},
    "modules.json": PIPELINE,
    "1_Pooling/config.json": {**MEAN, "word_embedding_dimension": 768},
    "config_sentence_transformers.json": {"__version__": {"sentence_transformers": "2.0.0"}},
    "sentence_bert_config.json": {"max_seq_length": 512, "do_lower_case": False},
}
MXBAI = "mixedbread-ai/mxbai-embed-large-v1"
MXBAI_FILES = {
    **BGE_FILES,
    "modules.json": PIPELINE_WITHOUT_NORMALIZE,
    "config_sentence_transformers.json": {
        "prompts": {"query": "Represent this sentence for searching relevant passages: ", "passage": ""},
    },
}
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def model_files(directory: Path, files: dict) -> Path:
    """Write ``files`` (name -> JSON value) under ``directory`` (made if need be) and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    return directory
