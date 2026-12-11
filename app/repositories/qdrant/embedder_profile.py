# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The profile of an embedder as a memory generation records it.

Stored vectors are comparable with a query vector only when the same model made them, with the same
pooling and the same text written before them, and a check of the width sees none of that. A
generation therefore records, next to the model and the width, the profile of the embedder: the
revision of the model, how it pools its token vectors, and the prefixes written before a stored text
and before a query. The effective values are those of the settings when they are set, and else those
of the model's profile.

A generation made before profiles records none of this. It holds what the code of that time made:
CLS pooling and no prefix, from a revision that nobody noted. ``claimed_record`` fills that in, so
a collection that exists today keeps starting and the check bites only when a setting or the model
changes.
"""
from typing import Any

from app.config.settings import settings
from app.repositories.embeddings.supported_models import profile_for

# The keys of the profile in the record of an embedder, in the order they are written. ``revision``
# is left out when the model has none; ``pooling`` is written only for the provider that pools (the
# others return a vector)
REVISION = "revision"
POOLING = "pooling"
QUERY_PREFIX = "query_prefix"
DOCUMENT_PREFIX = "document_prefix"
PROFILE_KEYS = (REVISION, POOLING, QUERY_PREFIX, DOCUMENT_PREFIX)
# Their values are text that may be empty or end in a space: a message shows them quoted
PREFIX_KEYS = (QUERY_PREFIX, DOCUMENT_PREFIX)

# The provider whose embedder this server pools itself
POOLING_PROVIDER = "TensorRT"
# What the server did before it knew profiles
LEGACY_POOLING = "cls"
LEGACY_PREFIX = ""


def profile_record(provider: str) -> dict[str, Any]:
    """The profile the settings give the embedder of ``provider``, as a record writes it.

    A setting that is blank leaves the value to the profile of ``EMBEDDING_MODEL``.
    """
    profile = profile_for(settings.EMBEDDING_MODEL)
    record: dict[str, Any] = {}
    if profile.revision is not None:
        record[REVISION] = profile.revision
    if provider == POOLING_PROVIDER:
        record[POOLING] = settings.EMBEDDING_POOLING or profile.pooling
    record[QUERY_PREFIX] = settings.EMBEDDING_QUERY_PREFIX or profile.query_prefix
    record[DOCUMENT_PREFIX] = settings.EMBEDDING_DOCUMENT_PREFIX or profile.document_prefix
    return record


def claimed_record(recorded: Any, wanted: dict[str, Any]) -> Any:
    """What a generation says about its embedder, with the profile it does not record filled in.

    A record made before profiles names no pooling and no prefix: it holds the vectors the code of
    that time made, CLS pooled and unprefixed. A generation that records nothing at all is taken to
    be the configured embedder (``wanted``) with that same profile. A record that is not a mapping
    is returned as it is, for the caller to call unreadable.
    """
    if recorded is None:
        recorded = {key: value for key, value in wanted.items() if key not in PROFILE_KEYS}
    if not isinstance(recorded, dict):
        return recorded
    legacy = {QUERY_PREFIX: LEGACY_PREFIX, DOCUMENT_PREFIX: LEGACY_PREFIX}
    if recorded.get("provider") == POOLING_PROVIDER:
        legacy[POOLING] = LEGACY_POOLING
    return legacy | recorded


def same_revision(found: Any, wanted: Any) -> bool:
    """Whether two records agree on the revision: a record that names none (the model had no pinned
    revision, or the generation is older than profiles) is not a difference."""
    return found is None or wanted is None or found == wanted
