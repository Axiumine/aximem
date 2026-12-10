# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Vulture whitelist: names that look unused but are used dynamically.

Each group needs a comment saying who consumes the names (framework hook, pydantic field ...). Prefer deleting
genuinely dead code over listing it here, and prefer
``[tool.vulture]`` in pyproject.toml for hook names that apply to a whole class of code
(validators, route decorators, stdlib hooks). Vulture does not scan
``tests/``, so a name only the tests read cannot be a vulture "use".

This file is only parsed by vulture and never imported or executed (pydantic fields are
not class attributes at runtime); the real imports keep each entry tied to its owner.
"""
from app.config.settings import Settings
from app.middleware.auth import TokenCache
from app.models.memory_models import (
    LinkedMemory,
    MemoryDetail,
    MemoryQueryResult,
    MemoryScore,
    MemorySummary,
    ObsoleteMatch,
)
from app.protocols.embedding_protocol import EmbeddingsAdapter
from app.repositories.embeddings.embedding_adapter import (
    _EmbeddingsCreateKwargs,
    _OneTextPerRequest,
)
from app.repositories.embeddings.gateway_adapter import GatewayEmbeddingsAdapter
from app.repositories.embeddings.model_profile import ModelProfile
from app.repositories.embeddings.supported_models import profile_for
from app.repositories.embeddings.tensorrt_embedder import TensorRTEmbedder
from app.repositories.embeddings.tensorrt_model import ModelFiles
from app.routes.cli.remote_executor import RemoteExecutor
from scripts.quality import registry
from test_harness.report import ReportIssue, ReportStep, WalkthroughReport

# --- pydantic-settings fields, populated from the environment / .env files ------------
# ENCODING_* and AGENT_* are read by name through getattr(settings, ...) via
# PROVENANCE_ENV_MAP in app/utils/provenance.py. SERVICE_DESCRIPTION is documented in
# docs/configuration.md and pinned by the test_settings_defaults snapshot; no application
# code reads it.
Settings.SERVICE_DESCRIPTION
Settings.ENCODING_AGENT
Settings.ENCODING_VERSION
Settings.AGENT_ID
Settings.AGENT_VERSION
Settings.AGENT_MODEL

# --- the contract of the model-profile work: written first, read by the tracks that wire it ------
# ``embed_query`` is the query side of every embeddings adapter, ``ModelProfile`` and ``profile_for`` hold what a
# model needs written before a text and how it pools, and the four settings let an operator override them. Each
# name leaves this group as the code that reads it lands, so a name left here after that is dead code.
EmbeddingsAdapter.embed_query
_OneTextPerRequest.embed_query
GatewayEmbeddingsAdapter.embed_query
TensorRTEmbedder.embed_query
ModelProfile.normalize
ModelProfile.query_prefix
ModelProfile.document_prefix
ModelProfile.native_dims
ModelProfile.matryoshka_dims
ModelProfile.external_data
profile_for
Settings.EMBEDDING_POOLING
Settings.EMBEDDING_QUERY_PREFIX
Settings.EMBEDDING_DOCUMENT_PREFIX
Settings.MODEL_WINDOW_CAP

# --- the files of a model with external data (tensorrt_model.py) ------------------------------------
# ``onnx_data`` and ``onnx_data_sha256`` are what the embedder and the reranker pass on to ``open_engine`` (as
# ``data_sha256``) for a model whose weights are in ``onnx/model.onnx_data``; the name leaves this group when they do.
ModelFiles.onnx_data
ModelFiles.onnx_data_sha256

# --- pydantic-settings hook, called by BaseSettings when it builds the sources ---------------
# settings_customise_sources keeps the working directory's settings file from naming the CLI's server (SR-1).
Settings.settings_customise_sources

# --- pydantic model fields, serialised in REST / MCP responses and report files -------
# The test_harness report models are validated from the agent-written report.json.
LinkedMemory.link_source_id
MemoryDetail.history_total
MemorySummary.similarity
MemoryScore.similarity
MemoryScore.rerank_score
MemoryQueryResult.query_cut
ObsoleteMatch.similarity
ReportStep.commands
ReportStep.observed
ReportIssue.severity
ReportIssue.what
ReportIssue.evidence
WalkthroughReport.steps

# --- TypedDict keys forwarded as **kwargs to third-party constructors -----------------
# The OpenAI-style embeddings clients read these keys.
_EmbeddingsCreateKwargs.input
_EmbeddingsCreateKwargs.dimensions

# --- Read-only observation accessors that the tests of live behaviour assert on -------
# Nothing in production calls these; they expose state that tests/ read to prove the
# cache hit/miss counts and which bearer token the CLI selected. vulture does not scan tests/.
TokenCache.stats
RemoteExecutor._token

# --- the quality gates (scripts/quality) ---------------------------------------------------------------------------------
# GPU_PROCESSES is read by tests/integration/test_pre_push_pipeline.py, which checks that the gates of one group, which run at
# the same time, hold no more engine pairs than the preflight's GPU budget allows.
registry.GPU_PROCESSES
