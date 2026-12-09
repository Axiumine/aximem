# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A test run on a Qdrant server that is not its own (the LAN cluster) touches only the collections it made.

The server of the maintainer's LAN also holds the live collections of Aximem and of other services. ``tests/qdrant_guard.py``
refuses every request that names a collection, an alias or a snapshot outside the prefixes of the run, and removes the
leftovers of killed runs. Nothing here reaches a server: the requests go to ``httpx.MockTransport``.
"""

import json
import time

import httpx
import pytest

from tests import qdrant_guard
from tests.qdrant_guard import ForeignCollection, refusal_for

LIVE = ["aximem_memories", "aximem_memories_v2", "semantica_entities", "startups", "axt", "t0123456789ab_memories", "AXT00000000abcdef_x"]


@pytest.fixture
def own(monkeypatch):
    """One prefix of this run; the guard knows no other."""
    monkeypatch.setattr(qdrant_guard, "OWN_PREFIXES", set())
    return qdrant_guard.new_prefix()


def test_a_prefix_says_when_the_run_began_and_is_not_taken_for_a_live_collection(own):
    found = qdrant_guard.RUN_NAME.match(f"{own}_live")

    assert found
    assert abs(int(found["began"], 16) - time.time()) < 60
    assert not any(qdrant_guard.RUN_NAME.match(f"{name}_x") or qdrant_guard.RUN_NAME.match(name) for name in LIVE)


def test_two_prefixes_of_the_same_second_differ(monkeypatch):
    monkeypatch.setattr(qdrant_guard, "OWN_PREFIXES", set())

    assert qdrant_guard.new_prefix(now=1_000) != qdrant_guard.new_prefix(now=1_000)


@pytest.mark.parametrize("name", LIVE)
def test_a_live_collection_is_not_one_of_the_run(own, name):
    assert not qdrant_guard.is_own(name)
    for method in ("GET", "PUT", "POST", "PATCH", "DELETE"):
        assert refusal_for(method, f"/collections/{name}"), (method, name)
        assert refusal_for(method, f"/collections/{name}/points/scroll"), (method, name)
        assert refusal_for(method, f"/collections/{name}/snapshots"), (method, name)


def test_the_collections_of_the_run_may_be_used_in_every_way(own):
    for method in ("GET", "PUT", "POST", "PATCH", "DELETE"):
        assert refusal_for(method, f"/collections/{own}_memories") == ""
        assert refusal_for(method, f"/collections/{own}_memories/points") == ""
        assert refusal_for(method, f"/collections/{own}_memories/index") == ""
    assert qdrant_guard.is_own(f"{own}_anything")


def test_a_prefix_of_another_run_in_this_process_is_not_this_ones(own):
    other = qdrant_guard.new_prefix(now=5)

    assert qdrant_guard.is_own(f"{other}_x")  # made by this process: it may use it
    assert not qdrant_guard.is_own("axt00000005ffffff_x")  # made by nobody here


@pytest.mark.parametrize(
    "path",
    ["/", "/collections", "/aliases", "/cluster", "/cluster/metadata/keys", "/healthz", "/readyz", "/metrics", "/telemetry", "/issues"],
)
def test_what_names_no_collection_may_be_read_and_never_changed(own, path):
    assert refusal_for("GET", path) == ""
    assert refusal_for("HEAD", path) == ""
    for method in ("PUT", "POST", "PATCH", "DELETE"):
        assert refusal_for(method, path), (method, path)


@pytest.mark.parametrize("path", ["/snapshots", "/snapshots/full", "/cluster/recover", "/cluster/peer/1", "/locks", "/unknown/path"])
def test_what_changes_the_storage_or_the_cluster_is_refused_in_every_form(own, path):
    for method in ("POST", "PUT", "DELETE"):
        assert refusal_for(method, path), (method, path)


def test_an_alias_change_must_name_collections_and_aliases_of_the_run_only(own):
    mine = json.dumps({"actions": [{"create_alias": {"collection_name": f"{own}_a", "alias_name": f"{own}_live"}}]}).encode()
    steal = json.dumps({"actions": [{"create_alias": {"collection_name": "aximem_memories", "alias_name": f"{own}_live"}}]}).encode()
    take = json.dumps({"actions": [{"delete_alias": {"alias_name": "aximem_memories_live"}}]}).encode()
    rename = json.dumps({"actions": [{"rename_alias": {"old_alias_name": f"{own}_a", "new_alias_name": "aximem_live"}}]}).encode()

    assert refusal_for("POST", "/collections/aliases", mine) == ""
    for body in (steal, take, rename, b"not json", b""):
        assert refusal_for("POST", "/collections/aliases", body), body
    assert refusal_for("DELETE", "/collections/aliases", mine)


def test_a_percent_encoded_name_is_read_as_the_name_it_stands_for(own):
    assert refusal_for("DELETE", "/collections/aximem%5Fmemories")
    assert refusal_for("DELETE", f"/collections/{own}%5Fx") == ""


def reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"result": {"collections": [], "aliases": []}})


@pytest.fixture
def guarded(own):
    """``httpx`` clients to ``http://qdrant.test:6333`` go through the guard, and reach a stand-in that always answers."""
    sent = []

    def record(request):
        sent.append((request.method, request.url.path))
        return reply(request)

    with qdrant_guard.install("http://qdrant.test:6333"):
        yield own, sent, record


def test_a_guarded_client_is_refused_before_anything_is_sent(guarded):
    own, sent, record = guarded
    with httpx.Client(base_url="http://qdrant.test:6333", transport=httpx.MockTransport(record)) as http:
        assert http.get("/collections").status_code == 200
        assert http.get(f"/collections/{own}_x").status_code == 200
        with pytest.raises(ForeignCollection, match="aximem_memories"):
            http.delete("/collections/aximem_memories")
        with pytest.raises(ForeignCollection):
            http.get("/collections/semantica_entities/points/scroll")
    assert sent == [("GET", "/collections"), ("GET", f"/collections/{own}_x")]


async def test_a_guarded_async_client_is_refused_too(guarded):
    own, sent, record = guarded
    async with httpx.AsyncClient(base_url="http://qdrant.test:6333", transport=httpx.MockTransport(record)) as http:
        assert (await http.put(f"/collections/{own}_x", json={})).status_code == 200
        with pytest.raises(ForeignCollection):
            await http.put("/collections/aximem_memories", json={})
    assert sent == [("PUT", f"/collections/{own}_x")]


def test_a_request_to_another_host_is_not_the_guards_business(guarded):
    _, sent, record = guarded
    with httpx.Client(base_url="http://a-local-fake.test:1", transport=httpx.MockTransport(record)) as http:
        http.delete("/collections/anything")
    assert sent == [("DELETE", "/collections/anything")]


def test_the_guard_is_taken_off_when_the_block_ends(own):
    sync_send, async_send = httpx.Client.send, httpx.AsyncClient.send

    with qdrant_guard.install("http://qdrant.test:6333"):
        assert httpx.Client.send is not sync_send
    assert (httpx.Client.send, httpx.AsyncClient.send) == (sync_send, async_send)
    with httpx.Client(base_url="http://qdrant.test:6333", transport=httpx.MockTransport(reply)) as http:
        assert http.delete("/collections/aximem_memories").status_code == 200  # nothing guards it any more


def test_a_run_that_installs_the_guard_twice_for_two_servers_guards_both(own):
    with qdrant_guard.install("http://one.test:6333"), qdrant_guard.install("http://two.test:6333"):
        for host in ("one.test", "two.test"):
            with httpx.Client(base_url=f"http://{host}:6333", transport=httpx.MockTransport(reply)) as http, pytest.raises(
                ForeignCollection,
            ):
                http.delete("/collections/aximem_memories")


NOW = 2_000_000_000
LONG_AGO = f"axt{NOW - qdrant_guard.STALE_AFTER_SECONDS - 60:08x}abcdef_live"
JUST_NOW = f"axt{NOW - 60:08x}abcdef_live"


def server(names: list[str], deleted: list[str]):
    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            deleted.append(request.url.path.removeprefix("/collections/"))
            return httpx.Response(200, json={"result": True})
        return httpx.Response(200, json={"result": {"collections": [{"name": name} for name in names], "aliases": []}})

    return handle


def test_the_sweep_removes_the_collections_of_killed_runs_and_nothing_else():
    deleted = []
    names = [*LIVE, LONG_AGO, JUST_NOW, "axt00000000abcdef_live", f"axt{NOW - 10 * 3600:08x}abcdef_live"]

    removed = qdrant_guard.sweep_stale("http://qdrant.test:6333", "key", now=NOW, transport=httpx.MockTransport(server(names, deleted)))

    assert sorted(removed) == sorted(["axt00000000abcdef_live", LONG_AGO])
    assert sorted(deleted) == sorted(removed)


def test_the_sweep_leaves_a_server_with_no_leftover_as_it_was():
    deleted = []

    assert qdrant_guard.sweep_stale("http://qdrant.test:6333", "key", now=NOW, transport=httpx.MockTransport(server(LIVE, deleted))) == []
    assert deleted == []


def test_the_sweep_goes_through_the_guard_only_by_being_suspended(own):
    """The sweep deletes collections of other runs; while it runs the guard lets those requests pass, and only then."""
    with qdrant_guard.install("http://qdrant.test:6333"), httpx.Client(
        base_url="http://qdrant.test:6333", transport=httpx.MockTransport(reply),
    ) as http:
        with qdrant_guard.suspended():
            assert http.delete("/collections/axt00000000abcdef_live").status_code == 200
        with pytest.raises(ForeignCollection):
            http.delete("/collections/axt00000000abcdef_live")


def test_a_name_that_only_looks_like_a_run_is_not_stale():
    assert not qdrant_guard.stale("axt00000000abcdef", NOW)  # no underscore: not a schema name
    assert not qdrant_guard.stale("axt0000000abcdef_live", NOW)  # one digit short
    assert not qdrant_guard.stale("AXT00000000ABCDEF_live", NOW)  # upper case
    assert not qdrant_guard.stale("xaxt00000000abcdef_live", NOW)
    assert qdrant_guard.stale("axt00000000abcdef_live", NOW)


def test_a_prefix_that_other_code_of_the_run_made_is_the_runs_too(own):
    harness_prefix = "harness0123456789"  # the throwaway server of the harness: 'harness' and ten hex digits

    assert refusal_for("DELETE", f"/collections/{harness_prefix}_memories")
    qdrant_guard.register(harness_prefix)

    assert refusal_for("DELETE", f"/collections/{harness_prefix}_memories") == ""
    assert refusal_for("DELETE", f"/collections/{harness_prefix[:-1]}x_memories")  # one digit apart is another run's
    assert refusal_for("DELETE", f"/collections/{own}_memories") == ""  # and the prefixes of the first kind still count
