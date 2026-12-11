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
from app.repositories.embeddings.model_profile import MAX_METADATA_BYTES, METADATA_FILES
from app.utils.token_window import MODEL_WINDOW

logger = logging.getLogger(__name__)

ONNX_FILE = "onnx/model.onnx"
# The one name the weights of a model that does not fit in the ONNX file itself may have
DATA_LOCATION = "model.onnx_data"
ONNX_DATA_FILE = f"onnx/{DATA_LOCATION}"
TOKENIZER_FILE = "tokenizer.json"
MANIFEST_FILE = "manifest.json"
MAX_SEQUENCE = MODEL_WINDOW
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
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "intfloat/e5-large-v2": "f169b11e22de13617baa190a028a32f3493550b6",
    "intfloat/multilingual-e5-base": "d128750597153bb5987e10b1c3493a34e5a4502a",
    "intfloat/multilingual-e5-large": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
    "mixedbread-ai/mxbai-embed-large-v1": "b33106f585b9ce46904ad7443a3b52b7a63e231c",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "BAAI/bge-reranker-large": "55611d7bca2a7133960a6d3b71e083071bbfc312",
    "BAAI/bge-reranker-v2-m3": "6f5ff65298512715a1e669753bc754d2bc8f367b",
}
# The SHA-256 of each file of a supported model at its pinned revision, by repository and file name.
# A file that is fetched or copied must match; the manifest only records the files of the others.
PINNED_SHA256: dict[str, dict[str, str]] = {
    "Xenova/ms-marco-MiniLM-L-12-v2": {
        ONNX_FILE: "3a6d50ce60de831c8c68197df674eeb878d4ff34bb1aca5d1f3cb346c9075dba",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "681b15ee0e4ec2cc2320b4e32e01266ebcbc8a84d55c9f0fac04cfefb7eece30",
        "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
    },
    "BAAI/bge-small-en-v1.5": {
        ONNX_FILE: "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
        "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "1_Pooling/config.json": "d1caf60c96f5fba2157c0c26b76d80818fad6cf0b8eb5e73ec372ff9818eba5c",
        "config_sentence_transformers.json": (
            "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56"
        ),
        "sentence_bert_config.json": (
            "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf"
        ),
    },
    "Xenova/bge-small-en-v1.5": {
        ONNX_FILE: "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "fa73f90bf92c8cace1fbcb709626306f2bdbc9ea3e5b5f94b440df9b6aa56350",
        "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    },
    "BAAI/bge-base-en-v1.5": {
        ONNX_FILE: "9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "bc00af31a4a31b74040d73370aa83b62da34c90b75eb77bfa7db039d90abd591",
        "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "1_Pooling/config.json": "c9bef85e8bbf4b2eab4941b3fb62bd33f88686748b478f2e264d256472d9643b",
        "config_sentence_transformers.json": (
            "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56"
        ),
        "sentence_bert_config.json": (
            "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf"
        ),
    },
    "Xenova/e5-small-v2": {
        ONNX_FILE: "b2a43b66f7f9b6f29643a21340ad7c03d2d91e6bd5d43429a77799a9ee880eb0",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "a45cbfdbc729148119afa0284a366fcaea47522a260790a02cd8aafba9fd5896",
        "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    },
    "intfloat/e5-small-v2": {
        ONNX_FILE: "b2a43b66f7f9b6f29643a21340ad7c03d2d91e6bd5d43429a77799a9ee880eb0",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f",
        "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
        "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
        "sentence_bert_config.json": (
            "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529"
        ),
    },
    "intfloat/e5-base-v2": {
        ONNX_FILE: "157f97ef1957d34f52efa26f8031371bf9043acc45460cec7ebe94631ac0e96b",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78",
        "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
        "1_Pooling/config.json": "f586ab6c734af7b8d14d898bfa7faa886f23b46f86dd1730514309893af13d75",
        "sentence_bert_config.json": (
            "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529"
        ),
    },
    "intfloat/multilingual-e5-small": {
        ONNX_FILE: "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
        TOKENIZER_FILE: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
        "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
        "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
        "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
        "sentence_bert_config.json": (
            "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529"
        ),
    },
    "nomic-ai/nomic-embed-text-v1.5": {
        ONNX_FILE: "147d5aa88c2101237358e17796cf3a227cead1ec304ec34b465bb08e9d952965",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "9ab00bd92cee80a569f708140b7b6c1661a65891ff3765b1519e181ba2f2c92b",
        "tokenizer_config.json": "d7e0000bcc80134debd2222220427e6bf5fa20a669f40a0d0d1409cc18e0a9bc",
        "modules.json": "f93c503b32fa7bc2e186843f0add961caa14eb68f7be516e327df3cadbcd541a",
        "1_Pooling/config.json": "3d6180f7233df2f529d65ea60c8db4af614fb78cbe99fd81103dcfeb9f8166a5",
        "config_sentence_transformers.json": (
            "482f42ca954f5a8d55bccbb437b8d6eb721ce19059c78330c815045ddd1a87eb"
        ),
        "sentence_bert_config.json": (
            "9ee3935137f87c9ce6662ae17fe7afb7c9c64744a41247359fd228dc37e627b3"
        ),
    },
    "Snowflake/snowflake-arctic-embed-m-v1.5": {
        ONNX_FILE: "bc6f7662487a0796e6f86229c8e5c3ab2f7059e08e0bb2f524125273f72171c4",
        TOKENIZER_FILE: "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
        "config.json": "d2dddc06af0aeeb7fd3289a3dee1ac76dce0c3df2467cadd26f5f731f8d7919b",
        "tokenizer_config.json": "0e83e9d7206b3ade43f8f2aeef523cf5d5b4a25b67af21b273de21972c0f58b7",
        "modules.json": "21ddb3037a55ebf4549eb5c1dc44c3f28f10b56ec7f1335c92fd90e5b30d88ac",
        "1_Pooling/config.json": "4bf279dd9204db673304cab6e7db8448f427412a0d87f04c3e19f1de55dd98cd",
        "config_sentence_transformers.json": (
            "705887b2d56911fa93be916a2457bcc38d289740c630e06b3684ba3abf61a071"
        ),
        "sentence_bert_config.json": (
            "b59d00070ef6dfc0bb74bc5d52717cb9d5c0a0f94b8edca6c04f241351cd8ccb"
        ),
    },
    "sentence-transformers/all-MiniLM-L6-v2": {
        ONNX_FILE: "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        TOKENIZER_FILE: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
        "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "1_Pooling/config.json": "4be450dde3b0273bb9787637cfbd28fe04a7ba6ab9d36ac48e92b11e350ffc23",
        "config_sentence_transformers.json": (
            "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3"
        ),
        "sentence_bert_config.json": (
            "fc1993fde0a95c24ec6c022539d41cf6e2f7c9721e5415d6fb6897472a9cd4b7"
        ),
    },
    "sentence-transformers/all-mpnet-base-v2": {
        ONNX_FILE: "74187b16d9c946fea252e120cfd7a12c5779d8b8b86838a2e4c56573c47941bd",
        TOKENIZER_FILE: "b8be2c30ba5dd723a6d5ee26d013da103d5408d92ddcb23747622f9e48f1d842",
        "config.json": "d46a3e04ded82bba22528424480697d394eeda6a27484e08c5bb2bdf5906cfa0",
        "tokenizer_config.json": "67f2ff7e223518e729869bb3a70f0caf8368fe549383fc11cfe2dfb42fffc268",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "1_Pooling/config.json": "a37f83ada23e7887be6b88f4998927dbeac0038af301553c7cd5461413bf1a56",
        "config_sentence_transformers.json": (
            "061ca9d39661d6c6d6de5ba27f79a1cd5770ea247f8d46412a68a498dc5ac9f3"
        ),
        "sentence_bert_config.json": (
            "cabfacded9272091a06ff595a46ef027a76ddf4ac9e77d0fcf11c605748f1667"
        ),
    },
    "cross-encoder/ms-marco-MiniLM-L-6-v2": {
        ONNX_FILE: "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "380e02c93f431831be65d99a4e7e5f67c133985bf2e77d9d4eba46847190bacc",
        "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    },
    "cross-encoder/ms-marco-MiniLM-L-12-v2": {
        ONNX_FILE: "2ac389ab6abe08dcbddf2c41a69b6a18853e0dca440adbc2abc1adfcee46483f",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "69a745055b0307584d2903ea5cf4e1899254e511834f358be80d049918b144d8",
        "tokenizer_config.json": "a5c2e5a7b1a29a0702cd28c08a399b5ecc110c263009d17f7e3b415f25905fd8",
    },
    "BAAI/bge-reranker-base": {
        ONNX_FILE: "15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b",
        TOKENIZER_FILE: "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e",
        "config.json": "289adf7ada1eb6b4afa7589a48a032d45a076cf2e46dcdb3b4cabc33be14f708",
        "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    },
    "mixedbread-ai/mxbai-rerank-base-v1": {
        ONNX_FILE: "acd44aff3ed526079ed44cffac2e549ce70805ea193d70973c98b67e09efec1a",
        TOKENIZER_FILE: "305674b4d785287feecfb5f73f24aa75e9b57c87c579cfe24fbd207987d4b4c4",
        "config.json": "96a72415c957a7300f3e322a368d88c82780a39f60f2b63152eec9c4d37c7aa2",
        "tokenizer_config.json": "aafc9f36a056307bf0cbfcbd42fe00d9df89083d23db6114466c8bfaedb09ce5",
    },
    "Alibaba-NLP/gte-reranker-modernbert-base": {
        ONNX_FILE: "c6d3226502addbcd4d2cf273802957ebf8a2a6bf94037dcb9b1d95bfc01e5d93",
        TOKENIZER_FILE: "2aea6ff4701d063e7e029b6be695a1659f2caaa2ae4fb0e8b18285818271becd",
        "config.json": "c9316ff715158502dad782f35454eee18de984160618dc30afe7508feb46b7ce",
        "tokenizer_config.json": "626c86908d7c711f93b0feffd8657b782cc2727b391f9be190240e8cafb626d5",
    },
    "BAAI/bge-large-en-v1.5": {
        ONNX_FILE: "69ed3f810d3b6d13f70dff9ca89966f39c0a0e877fb88211be7bcc070df2a2ce",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "446712fac367857b4b1302762fe1cd7bfa8b3c4b77b4dc5d77c4025407660896",
        "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "1_Pooling/config.json": "e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352",
        "config_sentence_transformers.json": (
            "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56"
        ),
        "sentence_bert_config.json": (
            "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf"
        ),
    },
    "intfloat/e5-large-v2": {
        ONNX_FILE: "f560bbc5da586764fc6ccf54990bac71f94e5a872ed4e1889039391c849cbcf8",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "2394ce5c9ffac96c88496de5d7a92f5d3fec1015b9d25f9f85545f13dfd7a269",
        "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
        "1_Pooling/config.json": "56c469dba9e31869bb7dfceb9b3d76ac06549d1ba869509d8eb4e8aeb31d62d1",
        "sentence_bert_config.json": (
            "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529"
        ),
    },
    "intfloat/multilingual-e5-base": {
        ONNX_FILE: "84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa",
        TOKENIZER_FILE: "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        "config.json": "9dab198f24c8c0879e481cf7822005d5ecbceedbacb390ffafa594e28d31bac4",
        "tokenizer_config.json": "efb5c0d09722e5fe59a462cd2a9976ee216d55b037597d997cd3fe833216da15",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
        "1_Pooling/config.json": "f586ab6c734af7b8d14d898bfa7faa886f23b46f86dd1730514309893af13d75",
        "sentence_bert_config.json": (
            "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529"
        ),
    },
    "intfloat/multilingual-e5-large": {
        ONNX_FILE: "bb5a52503a3ef35247f5b5ae6c473aaae60505dd3ffaef56d7b69e2f84683c05",
        TOKENIZER_FILE: "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        ONNX_DATA_FILE: "0cf1883fee81c63819a44e2ba0efa51d4043d9759685a4ebebbde97e0623d15c",
        "config.json": "e42d98d0c211928d788467aa951000391017f647c76ca8ce2ef6dd8d0c9ce5ca",
        "tokenizer_config.json": "efb5c0d09722e5fe59a462cd2a9976ee216d55b037597d997cd3fe833216da15",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
        "1_Pooling/config.json": "56c469dba9e31869bb7dfceb9b3d76ac06549d1ba869509d8eb4e8aeb31d62d1",
        "sentence_bert_config.json": (
            "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529"
        ),
    },
    "mixedbread-ai/mxbai-embed-large-v1": {
        ONNX_FILE: "adb53ed475faa339bfad3bd2bdb7e6a30b4f47280ade9811f81bef7953f9ab77",
        TOKENIZER_FILE: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "config.json": "ce13f118fc183c005236901d2662ced752de632ebb161e6af800aadda2d176f7",
        "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
        "modules.json": "8f4b264b80206c830bebbdcae377e137925650a433b689343a63bdc9b3145460",
        "1_Pooling/config.json": "13e69897522ee8255104483ed9f219465d1be3936654a54a318758738052789e",
        "config_sentence_transformers.json": (
            "6229fc7b7366a1324ced5df4561f60c2cb9bf7959fee47a6ff276724c29598c5"
        ),
        "sentence_bert_config.json": (
            "ec8e29d6dcb61b611b7d3fdd2982c4524e6ad985959fa7194eacfb655a8d0d51"
        ),
    },
    "BAAI/bge-m3": {
        ONNX_FILE: "f84251230831afb359ab26d9fd37d5936d4d9bb5d1d5410e66442f630f24435b",
        TOKENIZER_FILE: "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
        ONNX_DATA_FILE: "1eebfb28493f67bba03ce0ef64bfdc7fc5a3bd9d7493f818bb1d78cd798416b4",
        "config.json": "26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa",
        "tokenizer_config.json": "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "1_Pooling/config.json": "e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352",
        "config_sentence_transformers.json": (
            "1eef72430e7194a1e59680e635aed81ffa083f05668dbc5bb1c56c04c0999c38"
        ),
        "sentence_bert_config.json": (
            "eb9b44b13c0f52a3b3685c3b1cbdea1ba8b04bea123b98f61610048940776eb1"
        ),
    },
    "BAAI/bge-reranker-large": {
        ONNX_FILE: "0528834a83cbe4b37fd20a887dd8f3dbdc6d924ffaaab51278d0a05364410117",
        TOKENIZER_FILE: "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e",
        ONNX_DATA_FILE: "e88670fb90657362754eee65d1e29ea14689dab61caca572051db8f6e5d9109c",
        "config.json": "25dda0319f57e9de243c32eb7ecefa0768271afac6b5d8a94ba7f779198ab102",
        "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
    },
    "BAAI/bge-reranker-v2-m3": {
        ONNX_FILE: "faae32b124a9d54afb7e89b5e9896e03c18a9552d56d1d6b273a709a83012486",
        TOKENIZER_FILE: "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
        ONNX_DATA_FILE: "f009aa6c6cf21986fd7e0021fa66b20ccce27abc6900a57c7109c8496811bcbe",
        "config.json": "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a",
        "tokenizer_config.json": "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4",
    },
}
# Models whose ONNX export is not in their own repository: the mirror that the graph, the tokenizer
# and the weights come from. The directory and the pins are the model's, the metadata is its own.
ONNX_SOURCES = {
    "intfloat/e5-small-v2": "Xenova/e5-small-v2",
    "BAAI/bge-reranker-v2-m3": "onnx-community/bge-reranker-v2-m3-ONNX",
}
# The revision of the model's own repository (its metadata), which is not the mirror's revision
PINNED_METADATA_REVISIONS = {
    "intfloat/e5-small-v2": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
    "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
}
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
        if (root / name).stat().st_size > MAX_METADATA_BYTES:
            (root / name).unlink()
            logger.warning(f"{name} of {repository} is over {MAX_METADATA_BYTES} bytes, removed")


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
    """Check ``digests`` and ``optional`` against the pins and the manifest; True if it holds them.

    A pinned file that is not there is not missed: the metadata of a model is looked for, and not
    every repository has all of it.
    """
    _check_pins(repository, root, digests | (optional or {}))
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
