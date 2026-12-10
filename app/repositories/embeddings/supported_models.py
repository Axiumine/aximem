# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The models whose profile the server knows, each proved by the model matrix, and the lookup.

The table starts empty: until a model is added, every repository gets the default profile
(today's behaviour). A model that has no metadata of its own and is not here is refused at start
with the missing field named.
"""
from app.repositories.embeddings.model_profile import ModelProfile

# The repository (as EMBEDDING_MODEL or RERANKING_MODEL names it) -> its profile
SUPPORTED_MODELS: dict[str, ModelProfile] = {}


def profile_for(repository: str, revision: str | None = None) -> ModelProfile:
    """The profile of a model: its entry in ``SUPPORTED_MODELS``, else the default one."""
    supported = SUPPORTED_MODELS.get(repository)
    if supported is not None:
        return supported
    return ModelProfile(repository=repository, revision=revision)
