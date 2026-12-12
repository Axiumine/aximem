# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Keeps a test run on a Qdrant server that is not its own (``AXIMEM_TEST_QDRANT_URL``) to the collections it made.

A server that already runs (a shared cluster) also holds the live collections of Aximem and of other services, so a test run there must
never read, write or delete anything outside the prefixes it chose. Three things keep it so:

* every prefix a test run uses comes from ``unique_prefix()``: ``axt`` + the start time in hex + a random part. A collection
  of that shape is a leftover of a test run, and nothing else on a server looks like one;
* ``install`` puts a guard in front of every HTTP request this process sends to the server: a request that names a collection
  (or an alias, or a snapshot) outside the prefixes of this process, or that changes the cluster, is refused before it is sent;
* ``sweep_stale`` removes the collections of killed runs (their prefix says when they began) that are older than
  ``STALE_AFTER_SECONDS``, and only those.

A subprocess that a test starts (the server, the commands) is not behind the guard of this process; it gets the prefix of the
test through its settings, as before.
"""

from __future__ import annotations

import contextlib
import json
import re
import time
import uuid
from collections.abc import Iterator
from urllib.parse import unquote, urlparse

import httpx

PREFIX_START = "axt"
PREFIX_LENGTH = len(PREFIX_START) + 8 + 6
# ``axt`` + the start of the run in seconds (8 hex digits) + 6 random hex digits, then the underscore the schema adds
RUN_NAME = re.compile(r"^axt(?P<began>[0-9a-f]{8})[0-9a-f]{6}_")
STALE_AFTER_SECONDS = 12 * 3600  # no gate run takes half a day, so a collection older than that belongs to a run that was killed

# What a run may read from a server without naming a collection of its own: the first segment of the path
READ_ONLY_ROOTS = frozenset({"healthz", "readyz", "livez", "metrics", "telemetry", "issues", "aliases", "cluster"})
READING = frozenset({"GET", "HEAD"})
ALIAS_KEYS = ("collection_name", "alias_name", "new_alias_name", "old_alias_name")

OWN_PREFIXES: set[str] = set()
_prefix_lengths: set[int] = set()
_guarded_hosts: set[str] = set()
_suspended = 0


class ForeignCollection(RuntimeError):  # noqa: N818 - a refusal of the guard, named for what it refuses
    """A request that a test run must not send to a server that is not its own."""


def new_prefix(now: float | None = None) -> str:
    """A collection prefix no other run uses and that ``sweep_stale`` can tell from anything else on a server."""
    began = int(time.time() if now is None else now)
    return register(f"{PREFIX_START}{began:08x}{uuid.uuid4().hex[:6]}")


def register(prefix: str) -> str:
    """Make ``prefix`` one of the run: the guard lets requests name it, and the end of the run removes its collections.

    The throwaway server of the harness picks a prefix of its own (``harness`` + 10 hex digits), in the process of the test.
    """
    OWN_PREFIXES.add(prefix)
    _prefix_lengths.add(len(prefix))
    return prefix


def is_own(name: str) -> bool:
    """Whether a collection or alias name begins with a prefix that this process made or registered."""
    return any(name[:length] in OWN_PREFIXES for length in _prefix_lengths)


def _alias_actions(body: bytes) -> list[str]:
    try:
        actions = json.loads(body).get("actions", [])
    except (ValueError, AttributeError):
        return ["(an unreadable or empty body)"]
    names: list[str] = []
    for action in actions if isinstance(actions, list) else []:
        for detail in action.values() if isinstance(action, dict) else []:
            if isinstance(detail, dict):
                names += [str(detail[key]) for key in ALIAS_KEYS if key in detail]
    return names


def _alias_refusal(method: str, path: str, body: bytes) -> str:
    foreign = [name for name in _alias_actions(body) if not is_own(name)]
    if method in READING or (method == "POST" and not foreign):
        return ""
    return f"{method} {path} names {foreign[0] if foreign else 'no alias'!r}, which is not an alias of this run"


def _collection_refusal(method: str, path: str, rest: list[str], body: bytes) -> str:
    if not rest:
        return "" if method in READING else f"{method} {path} changes the list of collections"
    if rest[0] == "aliases":
        return _alias_refusal(method, path, body)
    if is_own(rest[0]):
        return ""
    return f"{method} {path} names the collection {rest[0]!r}, which is not of this run"


def refusal_for(method: str, path: str, body: bytes = b"") -> str:
    """Why a test run may not send this request, or an empty string when it may."""
    method = method.upper()
    segments = [unquote(part) for part in path.split("/") if part]
    if not segments or segments[0] in READ_ONLY_ROOTS:
        return "" if method in READING else f"{method} {path} changes the server"
    if segments[0] != "collections":
        return f"{method} {path} is not a request that a test run may send to a server that is not its own"
    return _collection_refusal(method, path, segments[1:], body)


def check(request: httpx.Request) -> None:
    """Raise ``ForeignCollection`` for a request to a guarded server that ``refusal_for`` refuses."""
    if _suspended or request.url.netloc.decode() not in _guarded_hosts:
        return
    try:
        body = request.content
    except httpx.RequestNotRead:  # a streamed body: only uploads of snapshots, which the path alone decides
        body = b""
    if why := refusal_for(request.method, request.url.path, body):
        raise ForeignCollection(f"refused, this test run does not own it: {why}")


@contextlib.contextmanager
def suspended() -> Iterator[None]:
    """Let the requests of ``sweep_stale`` through: it deletes what the guard keeps the tests from touching."""
    global _suspended  # noqa: PLW0603 - a counter that the guard reads for every request
    _suspended += 1
    try:
        yield
    finally:
        _suspended -= 1


@contextlib.contextmanager
def install(url: str) -> Iterator[None]:
    """Put the guard in front of the requests of ``httpx`` clients to ``url`` until the block ends."""
    host = urlparse(url).netloc
    sync_send, async_send = httpx.Client.send, httpx.AsyncClient.send

    def guarded_send(self, request, *args, **kwargs):
        check(request)
        return sync_send(self, request, *args, **kwargs)

    async def guarded_async_send(self, request, *args, **kwargs):
        check(request)
        return await async_send(self, request, *args, **kwargs)

    _guarded_hosts.add(host)
    httpx.Client.send, httpx.AsyncClient.send = guarded_send, guarded_async_send  # type: ignore[method-assign,assignment]
    try:
        yield
    finally:
        httpx.Client.send, httpx.AsyncClient.send = sync_send, async_send  # type: ignore[method-assign]
        _guarded_hosts.discard(host)


def stale(name: str, now: float) -> bool:
    """Whether ``name`` is a collection of a test run that began more than ``STALE_AFTER_SECONDS`` ago."""
    found = RUN_NAME.match(name)
    return bool(found) and now - int(found["began"], 16) > STALE_AFTER_SECONDS


def sweep_stale(
    url: str, api_key: str, now: float | None = None, transport: httpx.BaseTransport | None = None,
) -> list[str]:
    """Delete the collections that killed test runs left on the server (their aliases go with them); return their names.

    Only a name of the shape ``new_prefix`` makes, with a start older than ``STALE_AFTER_SECONDS``, is deleted: a run
    that is going on, a run of another machine and everything else on the server stay.
    """
    now = time.time() if now is None else now
    removed: list[str] = []
    with suspended(), httpx.Client(base_url=url, headers={"api-key": api_key}, timeout=30, transport=transport) as http:
        for collection in http.get("/collections").json()["result"]["collections"]:
            if stale(collection["name"], now):
                http.delete(f"/collections/{collection['name']}")
                removed.append(collection["name"])
    return removed
