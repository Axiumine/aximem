# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""A change of Markdown files alone leaves out the gates it cannot fail (scripts/quality/changes.py), on real git history."""

import json
import subprocess

import pytest

from scripts.quality import changes, cli, core, registry, test_inputs, testing


def _git(root, *args):
    return subprocess.run(  # nosec B603 B607  # noqa: S603 - git on a scratch repository
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.hooksPath=/dev/null", *args],  # noqa: S607 - git of PATH
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _commit(root, files=(), removed=()):
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"{name}\n", encoding="utf-8")
    for name in removed:
        (root / name).unlink()
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "c")
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path, monkeypatch):
    for name in [name for name in __import__("os").environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name)
    _git(tmp_path, "init", "-q")
    monkeypatch.setattr(core, "ROOT", tmp_path)
    return tmp_path


def test_only_a_change_whose_every_file_is_markdown_counts(repository):
    base = _commit(repository, ["app/a.py", "docs/a.md"])
    assert changes.markdown_only(base) == []  # an empty change is not a change of documents
    _commit(repository, ["docs/b.md"], removed=["docs/a.md"])
    documents = _commit(repository, ["README.md"])
    assert sorted(changes.markdown_only(base)) == ["README.md", "docs/a.md", "docs/b.md"]

    _commit(repository, [".env.example", "c.md"])
    assert changes.markdown_only(documents) == []


def test_a_source_file_renamed_to_a_document_is_a_removed_source_file(repository):
    base = _commit(repository, ["app/a.py"])
    _git(repository, "mv", "app/a.py", "a.md")
    _commit(repository)

    assert changes.markdown_only(base) == []


@pytest.mark.parametrize("base", ["", "0" * 40, "no-such-ref"])
def test_a_base_that_git_cannot_compare_with_means_a_full_run(repository, base):
    _commit(repository, ["a.md"])

    assert changes.markdown_only(base) == []


@pytest.mark.parametrize(("event", "ref", "payload", "expected"), [
    ("pull_request", "7/merge", {"pull_request": {"base": {"sha": "abc"}}}, "abc"),
    ("push", "dev", {"before": "def"}, "def"),
    ("push", "main", {"before": "def"}, "def"),
    ("push", "feat/x", {"before": "def"}, "origin/dev"),
    ("workflow_dispatch", "dev", {}, ""),
])
def test_what_a_run_of_actions_is_compared_with(tmp_path, event, ref, payload, expected):
    file = tmp_path / "event.json"
    file.write_text(json.dumps(payload), encoding="utf-8")

    environment = {"GITHUB_EVENT_NAME": event, "GITHUB_REF_NAME": ref, "GITHUB_EVENT_PATH": str(file)}

    assert changes.event_base(environment) == expected


@pytest.mark.parametrize(("documents", "answer"), [(["a.md"], "true"), ([], "false")])
def test_the_step_writes_its_answer_to_the_output_of_actions(tmp_path, monkeypatch, documents, answer):
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(changes, "event_documents", lambda _environment: documents)

    assert changes.main() == 0
    assert output.read_text(encoding="utf-8") == f"docs_only={answer}\n"


def _push(monkeypatch, documents):
    ran = []
    monkeypatch.setattr(registry, "GATES", {
        name: (lambda _ctx, name=name: (ran.append(name) or True, ""), "") for name in registry.GATES
    })
    monkeypatch.setattr(changes, "pushed_documents", lambda: documents)
    for variable in ("SKIP", "ONLY", "QUALITY_FULL"):
        monkeypatch.delenv(variable, raising=False)
    assert cli.run_stage("pre-push") == 0
    return set(ran)


def test_a_push_of_documents_runs_only_the_gates_a_document_can_fail(monkeypatch, capsys):
    assert _push(monkeypatch, ["README.md"]) == registry.DOCS_GATES
    assert "only Markdown files changed" in capsys.readouterr().out


def test_a_push_of_code_runs_every_gate_and_so_does_a_full_run_of_documents(monkeypatch):
    every = {name for group in registry.STAGES["pre-push"] for name in group}
    assert _push(monkeypatch, []) == every

    monkeypatch.setattr(changes, "pushed_documents", lambda: ["a.md"])
    monkeypatch.setenv("QUALITY_FULL", "1")
    assert cli.stage_documents("pre-push") == []


def test_the_tests_gate_runs_the_readers_of_the_documents_without_coverage(monkeypatch):
    calls = []
    monkeypatch.setattr(test_inputs, "readers", lambda _root, entries: calls.append(entries) or ["tests/integration/test_x.py"])
    monkeypatch.setattr(testing, "run_in_two_processes", lambda targets, extra, **kwargs: calls.append((targets, kwargs)) or (True, ""))

    assert testing.gate_tests(core.Ctx(stage="pre-push", files=None, docs=["docs/a/b.md", "docs/c.md", "SECURITY.md"])) == (True, "")
    assert calls[0] == ["SECURITY.md", "docs/"]
    assert calls[1][0] == ["tests/integration/test_x.py"]
    assert calls[1][1]["coverage"] is False


def test_the_tests_gate_is_skipped_when_no_test_reads_the_documents(monkeypatch):
    monkeypatch.setattr(test_inputs, "readers", lambda _root, _entries: [])

    with pytest.raises(core.Skip):
        testing.gate_tests(core.Ctx(stage="pre-push", files=None, docs=["a.md"]))
