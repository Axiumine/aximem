# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The rules of the pipeline: ``release.yml``, ``ci.yml``, the PR-Agent review, and hooks that run one quick gate at a time.

Two workflows run on a pull request: ``pr-agent.yml``, a call of the shared review workflow with no step of its own, and
``ci.yml``, the gates that are too slow for a hook (semgrep, pylint, architecture), which can never reach the GPU runner.
``release.yml`` runs on a release tag, or by hand as a dry run that publishes
nothing, its jobs strictly one after the other: four on hosted runners and exactly three (``gpu-tests``, ``gpu-model-matrix``,
``gpu-mutation``) on the self-hosted GPU runner (docs/ci-runner.md), whose rules are in ``test_gpu_release_jobs.py``.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.quality import registry, security

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
RELEASE = WORKFLOWS_DIR / "release.yml"
PR_AGENT = WORKFLOWS_DIR / "pr-agent.yml"
CI = WORKFLOWS_DIR / "ci.yml"
CI_TEXT = CI.read_text(encoding="utf-8")
CI_DOCUMENT = yaml.safe_load(CI_TEXT)
CI_JOB = CI_DOCUMENT["jobs"]["static"]
CI_GATES = ["semgrep", "pylint", "architecture"]
# A fork gets a hosted runner and Dependabot its own. `podman` is a label that the GPU runner does not have: it runs no container.
CI_RUNS_ON = (
    "${{ github.event.pull_request.head.repo.fork && fromJSON('[\"ubuntu-latest\"]') "
    "|| github.event.pull_request.user.login == 'dependabot[bot]' && 'dependabot-ci' "
    "|| fromJSON('[\"self-hosted\",\"Linux\",\"X64\",\"podman\"]') }}"
)
TEXT = RELEASE.read_text(encoding="utf-8")
DOCUMENT = yaml.safe_load(TEXT)
TRIGGERS = DOCUMENT.get("on", DOCUMENT.get(True))  # YAML reads a bare `on` as the boolean True
JOBS = DOCUMENT["jobs"]
STEPS = [(name, step) for name, job in JOBS.items() for step in job["steps"]]
CHAIN = ["checks", "gpu-tests", "gpu-model-matrix", "gpu-mutation", "build", "github-release", "publish"]
GPU_JOBS = ["gpu-tests", "gpu-model-matrix", "gpu-mutation"]
HOSTED_JOBS = [name for name in CHAIN if name not in GPU_JOBS]
PUBLISHING_JOBS = ["github-release", "publish"]
PINNED_ACTION = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")

COMMIT_GATES = [
    "ruff", "imports", "bandit", "vulture", "radon-cc", "radon-mi", "code-caps", "shellcheck", "actionlint", "reuse",
]
PUSH_GATES = [*COMMIT_GATES, "mypy"]
RELEASE_GATES = [*COMMIT_GATES, "semgrep", "mypy", "pylint", "architecture", "package", "wheel", "sbom", "trivy", "malware", "vex"]


def _runs(job):
    return [step.get("run", "") for step in JOBS[job]["steps"]]


def test_the_workflows_are_ci_yml_release_yml_and_pr_agent_yml_and_there_is_no_dependabot():
    assert sorted(path.name for path in WORKFLOWS_DIR.iterdir()) == ["ci.yml", "pr-agent.yml", "release.yml"]
    assert not (ROOT / ".github" / "dependabot.yml").exists()


def test_pr_agent_only_calls_the_shared_review_workflow_at_a_commit():
    jobs = yaml.safe_load(PR_AGENT.read_text(encoding="utf-8"))["jobs"]

    assert list(jobs) == ["pr-agent"]
    assert not {"steps", "runs-on"} & set(jobs["pr-agent"])
    assert jobs["pr-agent"]["uses"].startswith("Axiumine/qodo-stack/.github/workflows/pr-agent-review.yml@")
    assert PINNED_ACTION.fullmatch(jobs["pr-agent"]["uses"])


def test_ci_runs_on_a_pull_request_into_main_and_on_nothing_else():
    assert CI_DOCUMENT.get("on", CI_DOCUMENT.get(True)) == {"pull_request": {"branches": ["main"]}}
    assert CI_DOCUMENT["concurrency"] == {"group": "ci-${{ github.ref }}", "cancel-in-progress": True}
    assert list(CI_DOCUMENT["jobs"]) == ["static"]


def test_ci_has_a_read_only_token_no_secret_and_pinned_actions():
    assert CI_DOCUMENT["permissions"] == {"contents": "read"}
    assert "permissions" not in CI_JOB
    assert "secrets." not in CI_TEXT
    assert not {"container", "services", "strategy", "environment", "if"} & set(CI_JOB)
    assert CI_JOB["timeout-minutes"] in range(1, 31)
    for step in CI_JOB["steps"]:
        assert "uses" not in step or PINNED_ACTION.fullmatch(step["uses"]), step
    assert CI_JOB["steps"][0]["with"]["persist-credentials"] is False


def test_ci_sends_a_fork_to_a_hosted_runner_and_no_pull_request_to_the_gpu_runner():
    assert CI_JOB["runs-on"] == CI_RUNS_ON
    # GitHub gives a job to a runner that has every label of the job: `podman` is one that pcgio-gpu (scripts/runner) has not
    assert "podman" not in {"self-hosted", "linux", "x64", "gpu"}
    installer = (ROOT / "scripts" / "runner" / "install-runner.sh").read_text(encoding="utf-8")
    assert 'LABEL="gpu"' in installer


def test_ci_runs_the_gates_that_the_hooks_leave_out():
    runs = [step["run"] for step in CI_JOB["steps"] if "run" in step]

    assert runs[1:] == [f"uv run --frozen --no-sync python -m scripts.quality gate {name}" for name in CI_GATES]
    assert set(CI_GATES) | set(PUSH_GATES) == set(RELEASE_GATES[: RELEASE_GATES.index("package")])
    assert not set(CI_GATES) & set(PUSH_GATES)
    assert not any("continue-on-error" in step or "if" in step for step in CI_JOB["steps"])


def test_it_runs_on_a_version_tag_or_by_hand_and_on_nothing_else():
    assert set(TRIGGERS) == {"push", "workflow_dispatch"}
    assert TRIGGERS["push"] == {"tags": ["v*.*.*"]}


def test_a_run_by_hand_has_one_input_that_is_off_by_default_and_a_tag_push_has_none():
    """The input lets one dry run prove the model matrix without a model change (``gpu-model-matrix``); a release never asks for it."""
    (name, spec), = TRIGGERS["workflow_dispatch"]["inputs"].items()

    assert (name, spec["type"], spec["default"]) == ("model_matrix", "boolean", False)
    assert set(TRIGGERS["workflow_dispatch"]) == {"inputs"}
    assert "inputs" not in TRIGGERS["push"]


def test_the_jobs_run_one_after_the_other():
    assert list(JOBS) == CHAIN
    assert [job.get("needs") for job in JOBS.values()][1:] == CHAIN[:-1]
    assert [job.get("needs") for job in JOBS.values()] == [None, *CHAIN[:-1]]  # a name, never a list: one chain, no fan-out


def test_a_job_never_starts_after_a_job_that_failed_or_was_left_out():
    """A job that names no status function gets ``success()`` of its needs; ``always()`` and friends would lift that."""
    for name, job in JOBS.items():
        assert not re.search(r"always\(\)|failure\(\)|cancelled\(\)|success\(\)|needs\.", str(job.get("if", ""))), name
    assert JOBS["checks"].get("if") is None  # a tag or a run by hand: the first job starts for both


def test_a_new_run_waits_for_the_one_before_it_and_cancels_nothing():
    assert DOCUMENT["concurrency"] == {"group": "release-${{ github.ref }}", "cancel-in-progress": False}


@pytest.mark.parametrize("name", HOSTED_JOBS)
def test_every_other_job_runs_on_a_hosted_runner_without_a_container(name):
    assert re.fullmatch(r"ubuntu-[\w.-]+", JOBS[name]["runs-on"])
    assert not {"container", "services", "strategy"} & set(JOBS[name])


@pytest.mark.parametrize(("name", "step"), [row for row in STEPS if "uses" in row[1]], ids=str)
def test_every_action_is_pinned_to_a_commit(name, step):
    assert PINNED_ACTION.fullmatch(step["uses"]), f"{name}: {step['uses']} is not pinned to a 40-hex commit"


def test_the_token_is_read_only_but_for_the_two_jobs_that_publish_and_there_is_no_secret():
    assert DOCUMENT["permissions"] == {"contents": "read"}
    assert {name: job["permissions"] for name, job in JOBS.items() if "permissions" in job} == {
        "github-release": {"contents": "write", "id-token": "write", "attestations": "write"},
        "publish": {"id-token": "write"},
    }
    assert "secrets." not in TEXT


def test_no_checkout_keeps_the_token_and_no_job_restores_a_cache():
    for name, step in STEPS:
        if step.get("uses", "").startswith("actions/checkout"):
            assert step["with"]["persist-credentials"] is False, name
        if step.get("uses", "").startswith("astral-sh/setup-uv"):
            assert step["with"]["enable-cache"] is False, name  # a cache that a branch wrote could reach a publishing run


def test_nothing_is_published_by_a_run_started_by_hand():
    assert [name for name, job in JOBS.items() if job.get("if") == "github.event_name == 'push'"] == PUBLISHING_JOBS
    assert JOBS["publish"]["environment"] == "pypi"
    assert JOBS["publish"]["steps"][-1]["uses"].startswith("pypa/gh-action-pypi-publish@")


def test_a_tag_without_its_changelog_section_fails_before_anything_is_installed():
    first = JOBS["checks"]["steps"][1]  # after the checkout

    assert first["if"] == "github.ref_type == 'tag'"
    assert "scripts.release.notes" in first["run"]


def test_the_checks_are_the_release_stage_with_the_pinned_trivy_and_without_the_tensorrt_libraries():
    assert _runs("checks")[-1] == "uv run --frozen --no-sync python -m scripts.quality stage release"
    assert "uv sync --locked --all-extras --dev --no-install-package tensorrt-cu13-libs" in _runs("checks")
    (trivy,) = [step for step in JOBS["checks"]["steps"] if step.get("name") == "Install trivy"]
    assert trivy["env"]["TRIVY_VERSION"] == security.TRIVY_VERSION
    assert re.fullmatch(r"[0-9a-f]{64}", trivy["env"]["TRIVY_SHA256"])
    assert "sha256sum --check" in trivy["run"]


def test_the_build_checks_what_the_package_holds_with_the_standard_library_alone():
    """``dist-check`` runs with no dependency installed: a third-party import at module level would break the release."""
    assert "uv run --no-project python -m scripts.quality dist-check dist" in _runs("build")

    result = subprocess.run(  # nosec B603 - the interpreter of this run, fixed argv
        [sys.executable, "-S", "-c", "import scripts.quality.cli"],  # -S: no site-packages
        cwd=ROOT, capture_output=True, text=True, check=False,
    )

    assert result.returncode == 0, result.stderr


def test_each_stage_runs_its_gates_one_at_a_time():
    expected = {"pre-commit": COMMIT_GATES, "pre-push": PUSH_GATES, "release": RELEASE_GATES}

    assert {stage: [[name] for name in names] for stage, names in expected.items()} == registry.STAGES


def test_no_stage_needs_a_gpu_or_docker():
    staged = set(RELEASE_GATES)

    assert not staged & {*registry.GPU_PROCESSES, "coverage", "qodana"}
    assert staged <= set(registry.GATES)


@pytest.mark.parametrize("hook", ["pre-commit", "pre-push"])
def test_the_hook_runs_its_stage(hook):
    assert f"python -m scripts.quality stage {hook}" in (ROOT / ".githooks" / hook).read_text(encoding="utf-8")


def test_trivy_skips_the_mutation_copy_of_the_project_that_git_ignores():
    """mutmut copies the project, uv.lock included, into ``mutants/``; its stale pins must not fail a scan of the real tree."""
    skipped = yaml.safe_load((ROOT / "trivy.yaml").read_text(encoding="utf-8"))["scan"]["skip-dirs"]

    assert "mutants" in skipped
    assert "mutants/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
