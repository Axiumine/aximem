# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The gates run the suites on the Qdrant server of the LAN and start no Docker container for it; without the settings they fail.

``AXIMEM_TEST_QDRANT_URL`` and ``AXIMEM_TEST_QDRANT_API_KEY`` come from the environment or the git-ignored ``.env``, reach the
pytest runs through their environment (never a command line), and are never printed. A contributor with no server sets
``AXIMEM_TEST_QDRANT_DOCKER=1``. Stand-ins record the runs, so nothing here starts a suite or reads a real ``.env``.
"""

from types import SimpleNamespace

import pytest

from scripts.quality import cli, core, testing

pytestmark = pytest.mark.real_gate_settings

REAL_SYSTEM_CA_BUNDLE = testing.system_ca_bundle  # the fixture below stands in for it in every other test

URL = "https://qdrant.example.test:6333"
KEY = "k3y-that-must-never-be-printed-0123456789abcdef"


def settings(monkeypatch, **found: str):
    """What ``.env`` and the environment hold: the names of ``found`` and nothing else of the settings."""
    monkeypatch.setattr(testing, "load_dotenv_values", lambda names: {n: v for n, v in found.items() if n in names})


def lan(monkeypatch):
    settings(monkeypatch, AXIMEM_TEST_QDRANT_URL=URL, AXIMEM_TEST_QDRANT_API_KEY=KEY)


@pytest.fixture(autouse=True)
def no_ca_bundle_unless_a_test_names_one(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(testing, "system_ca_bundle", lambda: "")


def test_the_two_settings_are_what_the_suites_get(monkeypatch):
    lan(monkeypatch)

    assert testing.qdrant_environment() == {"AXIMEM_TEST_QDRANT_URL": URL, "AXIMEM_TEST_QDRANT_API_KEY": KEY}


@pytest.mark.parametrize(("found", "named"), [
    ({}, ["AXIMEM_TEST_QDRANT_URL", "AXIMEM_TEST_QDRANT_API_KEY"]),
    ({"AXIMEM_TEST_QDRANT_URL": URL}, ["AXIMEM_TEST_QDRANT_API_KEY"]),
    ({"AXIMEM_TEST_QDRANT_API_KEY": KEY}, ["AXIMEM_TEST_QDRANT_URL"]),
    ({"AXIMEM_TEST_QDRANT_URL": "", "AXIMEM_TEST_QDRANT_API_KEY": KEY}, ["AXIMEM_TEST_QDRANT_URL"]),
])
def test_a_missing_setting_fails_with_the_cause_and_starts_no_container(monkeypatch, found, named):
    settings(monkeypatch, **found)

    with pytest.raises(core.MissingToolError) as refused:
        testing.qdrant_environment()

    message = str(refused.value)
    assert all(name in message for name in named)
    assert ".env" in message
    assert "AXIMEM_TEST_QDRANT_DOCKER=1" in message  # the way for a contributor who has no server
    assert KEY not in message
    assert URL not in message


def test_a_contributor_with_no_server_asks_for_docker_and_the_url_is_cleared(monkeypatch):
    settings(monkeypatch, AXIMEM_TEST_QDRANT_DOCKER="1", AXIMEM_TEST_QDRANT_URL=URL, AXIMEM_TEST_QDRANT_API_KEY=KEY)

    assert testing.qdrant_environment() == {"AXIMEM_TEST_QDRANT_URL": "", "AXIMEM_TEST_QDRANT_API_KEY": ""}


@pytest.mark.parametrize("value", ["", "0", "yes", "true"])
def test_only_a_one_chooses_docker(monkeypatch, value):
    settings(monkeypatch, AXIMEM_TEST_QDRANT_DOCKER=value)

    with pytest.raises(core.MissingToolError):
        testing.qdrant_environment()


def test_the_settings_are_read_from_the_process_environment_before_the_dotenv_file(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("AXIMEM_TEST_QDRANT_URL=http://from-the-file.test:1\nAXIMEM_TEST_QDRANT_API_KEY=from-the-file\n")
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setenv("AXIMEM_TEST_QDRANT_URL", URL)
    monkeypatch.delenv("AXIMEM_TEST_QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("AXIMEM_TEST_QDRANT_DOCKER", raising=False)

    assert testing.qdrant_environment() == {"AXIMEM_TEST_QDRANT_URL": URL, "AXIMEM_TEST_QDRANT_API_KEY": "from-the-file"}


def test_an_https_server_gets_the_ca_bundle_of_the_machine_and_verification_stays_on(monkeypatch):
    lan(monkeypatch)
    monkeypatch.setattr(testing, "system_ca_bundle", lambda: "/etc/ssl/certs/the-bundle.crt")

    environment = testing.qdrant_environment()

    assert environment["SSL_CERT_FILE"] == "/etc/ssl/certs/the-bundle.crt"
    assert not any("VERIFY" in name.upper() for name in environment)  # nothing here turns verification off


def test_a_bundle_the_user_already_named_is_kept(monkeypatch):
    lan(monkeypatch)
    monkeypatch.setenv("SSL_CERT_FILE", "/home/me/my-ca.pem")
    monkeypatch.setattr(testing, "system_ca_bundle", lambda: "/etc/ssl/certs/the-bundle.crt")

    assert "SSL_CERT_FILE" not in testing.qdrant_environment()  # the process environment already carries it into the run


def test_a_plain_http_server_needs_no_bundle(monkeypatch):
    settings(monkeypatch, AXIMEM_TEST_QDRANT_URL="http://qdrant.example.test:6333", AXIMEM_TEST_QDRANT_API_KEY=KEY)
    monkeypatch.setattr(testing, "system_ca_bundle", lambda: "/etc/ssl/certs/the-bundle.crt")

    assert "SSL_CERT_FILE" not in testing.qdrant_environment()


def test_the_bundle_of_the_machine_is_the_first_file_that_exists(monkeypatch, tmp_path):
    present = tmp_path / "ca.crt"
    present.write_text("x")
    monkeypatch.setattr(testing, "CA_BUNDLES", (str(tmp_path / "absent.crt"), str(present)))
    monkeypatch.setattr(testing.ssl, "get_default_verify_paths", lambda: SimpleNamespace(cafile=None))

    assert REAL_SYSTEM_CA_BUNDLE() == str(present)

    monkeypatch.setattr(testing, "CA_BUNDLES", (str(tmp_path / "absent.crt"),))
    assert REAL_SYSTEM_CA_BUNDLE() == ""


def runs_of(gate, monkeypatch, ctx=None):
    """Every (argv, env) that a gate hands to pytest or mutmut."""
    seen = []
    monkeypatch.setattr(testing, "run", lambda argv, **kwargs: seen.append((argv, kwargs.get("env") or {})) or (0, ""))
    monkeypatch.setattr(testing, "docker_ready", lambda: True)
    gate(ctx or core.Ctx(stage="pre-push", files=None))
    return seen


def test_the_process_that_holds_the_server_gets_the_settings(monkeypatch):
    lan(monkeypatch)
    seen = [(argv, env) for argv, env in runs_of(testing.gate_tests, monkeypatch) if "erase" not in argv]

    (heavy,) = [env for argv, env in seen if "-n" not in argv]
    assert heavy["AXIMEM_TEST_QDRANT_URL"] == URL
    assert heavy["AXIMEM_TEST_QDRANT_API_KEY"] == KEY


def test_the_parallel_processes_do_not_get_them(monkeypatch):
    lan(monkeypatch)
    seen = [(argv, env) for argv, env in runs_of(testing.gate_tests, monkeypatch) if "erase" not in argv]

    (light,) = [env for argv, env in seen if "-n" in argv]
    assert "AXIMEM_TEST_QDRANT_URL" not in light
    assert "AXIMEM_TEST_QDRANT_API_KEY" not in light


@pytest.mark.parametrize("name", ["tests", "tests-fast", "snapshots", "memray", "mutation"])
def test_every_gate_that_runs_the_models_fails_with_the_cause_without_the_settings(monkeypatch, name):
    settings(monkeypatch)
    monkeypatch.setattr(testing, "run", lambda *a, **k: pytest.fail("no pytest may start"))
    monkeypatch.setattr(testing, "check_tests", lambda *a, **k: pytest.fail("no pytest may start"))
    monkeypatch.setenv("MUTATION_TARGETS", "app.utils.*")

    result = cli.run_gate(name, core.Ctx(stage="pre-push", files=None))

    assert result.status == "FAIL"
    assert "AXIMEM_TEST_QDRANT_URL" in result.output
    assert "AXIMEM_TEST_QDRANT_DOCKER=1" in result.output


def test_snapshots_and_the_memory_budgets_get_the_settings(monkeypatch):
    lan(monkeypatch)
    envs = []
    monkeypatch.setattr(testing, "check_tests", lambda argv, **kwargs: envs.append(kwargs.get("env")) or (True, ""))

    testing.gate_snapshots(core.Ctx(stage="pre-push", files=None))
    testing.gate_memray(core.Ctx(stage="pre-push", files=None))

    assert envs == [{"AXIMEM_TEST_QDRANT_URL": URL, "AXIMEM_TEST_QDRANT_API_KEY": KEY}] * 2


def test_the_cluster_suite_never_gets_the_lan_server(monkeypatch):
    """It stops and kills nodes, so it starts its own through Docker: the settings are cleared for it."""
    lan(monkeypatch)
    seen = []
    monkeypatch.setattr(testing, "check_tests", lambda argv, **kwargs: seen.append((argv, kwargs["env"])) or (True, ""))
    monkeypatch.setattr(testing, "run", lambda *a, **k: (0, ""))
    monkeypatch.setattr(testing, "docker_ready", lambda: True)

    testing.gate_e2e_qdrant(core.Ctx(stage="pre-push", files=None))

    assert seen
    for _, env in seen:
        assert env["AXIMEM_TEST_QDRANT_URL"] == ""
        assert env["AXIMEM_TEST_QDRANT_API_KEY"] == ""


def test_the_key_is_never_on_a_command_line_and_the_url_neither(monkeypatch):
    lan(monkeypatch)
    seen = runs_of(testing.gate_tests, monkeypatch)
    seen += runs_of(testing.gate_tests_fast, monkeypatch, core.Ctx(stage="pre-commit", files=["app/a.py"]))

    assert seen
    for argv, _ in seen:
        assert KEY not in " ".join(argv)
        assert URL not in " ".join(argv)
