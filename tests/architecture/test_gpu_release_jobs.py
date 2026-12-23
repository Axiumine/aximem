# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The three jobs of ``release.yml`` that run on the self-hosted runner, and everything that decides who can run code there.

The runner is a PC of the maintainer with the LAN around it, and the repository is public. The rule this file enforces replaces
"no workflow uses the self-hosted runner": exactly **three jobs** of the **one** workflow, ``gpu-tests``, ``gpu-model-matrix``
and ``gpu-mutation``, run there, with fixed labels. Only a push of a release tag, or a run of ``main`` started by hand, starts
them: never a pull request, a fork, a schedule or a workflow that another one triggers. They hold a read-only token and no secret,
start no container, call only the gates that need the GPU, and run strictly after the static checks and before the build. Any
change that widens one of these fails here, and the commit that makes it has to say why (docs/ci-runner.md, "Who can run code on
the runner").
"""

import os
import re
import shutil
import subprocess  # nosec B404 - bash and git with fixed argument lists, over a scratch repository
from pathlib import Path

import pytest
import yaml

from scripts.quality import model_matrix, registry

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
RELEASE = WORKFLOWS_DIR / "release.yml"
TEXT = RELEASE.read_text(encoding="utf-8")
DOCUMENT = yaml.safe_load(TEXT)
TRIGGERS = DOCUMENT.get("on", DOCUMENT.get(True))  # YAML reads a bare `on` as the boolean True
ALL_JOBS = DOCUMENT["jobs"]

LABELS = ["self-hosted", "linux", "gpu"]
GPU_JOBS = ["gpu-tests", "gpu-model-matrix", "gpu-mutation"]
JOBS = {name: ALL_JOBS[name] for name in GPU_JOBS}
# The minutes a job may take: the ones of the first version of these jobs. A change may tighten them, never widen them.
TIMEOUTS = {"gpu-tests": 240, "gpu-model-matrix": 240, "gpu-mutation": 300}
# The gates a job calls, in order. What the runner may ask scripts.quality for: the gates that need the GPU and a real Qdrant. The
# static gates run on a hosted runner; qodana and e2e-qdrant need Docker and run in scripts/release.sh.
GATES = {"gpu-tests": ["tests", "coverage", "memray"], "gpu-model-matrix": ["model-matrix"], "gpu-mutation": ["mutation"]}
GATE_COMMAND = re.compile(r"scripts\.quality\s+gate\s+([\w-]+)")
ALLOWED_COMMANDS = (
    re.compile(r"uv run --frozen python -m scripts\.quality gate [\w-]+"),
    re.compile(r"uv sync --locked --all-extras --dev"),
    re.compile(r"python3 -m scripts\.runner\.preflight"),
    re.compile(r"python3 -m scripts\.runner\.qdrant_node (start|stop)"),
    re.compile(r"bash scripts/release/previous-release\.sh [A-Z_]+"),
)
# The one condition of the jobs: a tag push, or a run of main started by hand. It says nothing of the models: a job that a condition
# leaves out leaves out every job after it, so the model matrix decides by itself (its gate reports SKIP) and the job succeeds.
CONDITION = "github.event_name == 'push' || github.ref == 'refs/heads/main'"
NAME_THE_BASE = "Name the previous release"
PREVIOUS_RELEASE = ROOT / "scripts" / "release" / "previous-release.sh"
# The variable that each job hands the commit of the previous release to, and the step env that the matrix job has beyond that.
BASE_VARIABLES = {"gpu-model-matrix": model_matrix.BASE_NAME, "gpu-mutation": "MUTATION_BASE"}
STEP_ENV = {"gpu-tests": set(), "gpu-model-matrix": {model_matrix.FORCE_NAME}, "gpu-mutation": {"MUTATION_TIMEOUT_S"}}
FORCE = "${{ github.event_name == 'workflow_dispatch' && inputs.model_matrix && '1' || '0' }}"
START = "python3 -m scripts.runner.qdrant_node start"
STOP = "python3 -m scripts.runner.qdrant_node stop"
INSTALL = "uv sync --locked --all-extras --dev"
PREFLIGHT = "python3 -m scripts.runner.preflight"


def _self_hosted(runs_on):
    """True for any runner that is not a hosted Ubuntu one (a list of labels, a group, a matrix expression)."""
    return runs_on is not None and not (isinstance(runs_on, str) and re.fullmatch(r"ubuntu-[\w.-]+", runs_on))


def _commands(job):
    return [step["run"].strip() for step in job["steps"] if "run" in step]


def _normalized(condition):
    return " ".join(str(condition).split())


def _gpu_text(name):
    job = JOBS[name]
    return " ".join(f"{step.get('name', '')} {step.get('uses', '')} {step.get('run', '')} {step.get('env', '')}" for step in job["steps"])


def test_exactly_three_jobs_of_the_release_workflow_run_on_a_self_hosted_runner():
    on_self_hosted = [name for name, job in ALL_JOBS.items() if _self_hosted(job.get("runs-on"))]
    mentioning = [path.name for path in WORKFLOWS_DIR.glob("*") if "self-hosted" in path.read_text(encoding="utf-8")]

    assert sorted(path.name for path in WORKFLOWS_DIR.iterdir()) == ["ci.yml", "pr-agent.yml", "release.yml"]
    assert on_self_hosted == GPU_JOBS
    # ci.yml names other self-hosted runners, never this one: test_workflows.py holds its labels
    assert sorted(mentioning) == ["ci.yml", "release.yml"]
    assert "gpu" not in yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8"))["jobs"]["static"]["runs-on"]


@pytest.mark.parametrize("name", GPU_JOBS)
def test_every_gpu_job_runs_on_the_fixed_labels_of_the_runner(name):
    assert JOBS[name]["runs-on"] == LABELS


def test_the_runner_is_registered_with_the_label_that_the_workflow_asks_for():
    installer = (ROOT / "scripts" / "runner" / "install-runner.sh").read_text(encoding="utf-8")

    assert f'LABEL="{LABELS[-1]}"' in installer
    assert 'RUNNER_NAME="pcgio-gpu"' in installer  # the name of the runner, which is not a label


def test_the_label_of_the_runner_is_known_to_actionlint():
    config = yaml.safe_load((ROOT / ".github" / "actionlint.yaml").read_text(encoding="utf-8"))

    assert config == {"self-hosted-runner": {"labels": [LABELS[-1]]}}


def test_it_runs_on_a_version_tag_and_by_hand_and_on_nothing_that_a_stranger_or_a_clock_can_start():
    assert set(TRIGGERS) == {"push", "workflow_dispatch"}
    assert TRIGGERS["push"] == {"tags": ["v*.*.*"]}
    for name in ("pull_request", "pull_request_target", "workflow_run", "schedule", "repository_dispatch", "issue_comment"):
        assert name not in TRIGGERS, name
    assert not re.search(
        r"^\s*(pull_request|pull_request_target|workflow_run|schedule|repository_dispatch|issue_comment)\s*:", TEXT, re.MULTILINE,
    )


@pytest.mark.parametrize("name", GPU_JOBS)
def test_a_gpu_job_starts_only_for_a_tag_push_or_a_run_of_main_by_hand(name):
    assert _normalized(JOBS[name]["if"]) == CONDITION
    # A push of this workflow is a tag push (the trigger names tags only), and a run by hand names its branch: main, or no GPU job.
    assert TRIGGERS["push"] == {"tags": ["v*.*.*"]}
    assert "pull_request" not in JOBS[name]["if"]


def test_the_gpu_jobs_come_after_the_checks_and_before_the_build_and_one_after_the_other():
    assert list(ALL_JOBS)[:4] == ["checks", *GPU_JOBS]
    assert [ALL_JOBS[name]["needs"] for name in (*GPU_JOBS, "build")] == ["checks", "gpu-tests", "gpu-model-matrix", "gpu-mutation"]


def test_the_token_is_read_only_and_no_gpu_job_asks_for_more_or_for_a_secret():
    assert DOCUMENT["permissions"] == {"contents": "read"}
    assert not any("permissions" in job for job in JOBS.values())
    assert "secrets." not in TEXT
    assert "defaults" not in DOCUMENT
    assert "env" not in DOCUMENT  # the one variable of the GPU jobs is theirs alone
    for name, job in JOBS.items():
        assert job["env"] == {"TAR_OPTIONS": "--no-same-owner"}, name  # tar cannot map owners in the namespace of a job
        text = _gpu_text(name)
        assert not re.search(r"github\.token|GH_TOKEN|GITHUB_TOKEN|id-token|AXIMEM_TEST_QDRANT|qdrant\.gio\.lan", text), name
        assert all("env" not in step or set(step["env"]) <= STEP_ENV[name] for step in job["steps"]), name


@pytest.mark.parametrize("name", GPU_JOBS)
def test_no_gpu_job_starts_a_container_a_service_or_docker(name):
    words = _gpu_text(name)

    assert not {"container", "services", "strategy"} & set(JOBS[name])
    assert not re.search(r"docker|podman|\bcontainer\b|tests/cluster|-m\s+cluster|qodana|e2e-qdrant", words, re.IGNORECASE)


@pytest.mark.parametrize("name", GPU_JOBS)
def test_every_gpu_job_ends_by_itself_in_a_time_no_longer_than_it_had_before(name):
    assert JOBS[name]["timeout-minutes"] in range(1, TIMEOUTS[name] + 1)


@pytest.mark.parametrize("name", GPU_JOBS)
def test_every_checkout_forgets_the_token_so_that_the_code_under_test_cannot_push(name):
    checkouts = [step for step in JOBS[name]["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")]

    assert len(checkouts) == 1
    assert checkouts[0]["with"]["persist-credentials"] is False
    assert JOBS[name]["steps"][0] is checkouts[0]


@pytest.mark.parametrize("name", GPU_JOBS)
def test_every_command_is_one_of_a_few_known_shapes(name):
    """A new `run:` line on the runner is a decision: it has to be added here, with the reason, in the same commit."""
    for command in _commands(JOBS[name]):
        assert any(shape.fullmatch(command) for shape in ALLOWED_COMMANDS), command


def test_the_workflow_asks_for_no_other_action_than_the_ones_that_it_needs_on_the_runner():
    uses = {step["uses"].split("@")[0] for job in JOBS.values() for step in job["steps"] if "uses" in step}

    assert uses == {"actions/checkout", "astral-sh/setup-uv"}


@pytest.mark.parametrize("name", GPU_JOBS)
def test_a_gpu_job_calls_only_its_own_gates_and_the_static_ones_stay_on_hosted_runners(name):
    named = [gate for command in _commands(JOBS[name]) for gate in GATE_COMMAND.findall(command)]
    on_hosted = {gate for group in registry.STAGES["release"] for gate in group}

    assert named == GATES[name]
    assert set(registry.GATES) >= set(named)
    assert not set(named) & on_hosted
    assert {"qodana", "e2e-qdrant"} & {gate for gates in GATES.values() for gate in gates} == set()  # both need Docker


@pytest.mark.parametrize("name", GPU_JOBS)
def test_the_preflight_comes_before_anything_is_installed_and_the_install_before_the_gates(name):
    commands = _commands(JOBS[name])
    gates = [index for index, command in enumerate(commands) if "scripts.quality gate" in command]

    assert commands[0] == PREFLIGHT
    assert commands.index(INSTALL) < min(gates)


def _positions(steps, command):
    return [index for index, step in enumerate(steps) if step.get("run", "").strip() == command]


@pytest.mark.parametrize("name", GPU_JOBS)
def test_every_job_runs_its_gates_against_a_node_of_its_own_and_stops_it_whatever_happens(name):
    steps = JOBS[name]["steps"]
    (start,), (stop,), (install,) = (_positions(steps, command) for command in (START, STOP, INSTALL))
    first_gate = min(index for index, step in enumerate(steps) if "scripts.quality gate" in step.get("run", ""))

    assert install < start < first_gate
    assert steps[stop]["if"] == "always()"
    assert stop == len(steps) - 1  # after the last gate: no gate runs without its node, and the node never outlives them


def test_a_gate_that_runs_the_suites_never_waits_on_a_condition_of_its_own():
    """Every step of a GPU job runs or the job fails: a step left out by a condition would be a gate that did not run."""
    for name, job in JOBS.items():
        conditional = [step["run"] for step in job["steps"] if "if" in step and "run" in step]

        assert conditional == [STOP], name
        assert not any("continue-on-error" in step for step in job["steps"]), name  # a failed gate fails the job
    assert "continue-on-error" not in TEXT


def _step(name, title):
    (step,) = [step for step in JOBS[name]["steps"] if step.get("name") == title]
    return step


@pytest.mark.parametrize("name", ["gpu-model-matrix", "gpu-mutation"])
def test_a_job_that_compares_with_the_previous_release_takes_the_whole_history_and_names_the_base_before_its_gate(name):
    steps = JOBS[name]["steps"]
    variable = BASE_VARIABLES[name]
    naming = _step(name, NAME_THE_BASE)
    gate = next(step for step in steps if "scripts.quality gate" in step.get("run", ""))

    assert steps[0]["with"]["fetch-depth"] == 0  # the tags are fetched with the history
    assert naming["run"] == f"bash scripts/release/previous-release.sh {variable}"
    assert "if" not in naming
    assert steps.index(naming) < steps.index(gate)
    assert "fetch-depth" not in JOBS["gpu-tests"]["steps"][0].get("with", {})


def test_the_mutation_job_mutates_since_the_previous_release_and_is_left_out_by_no_condition():
    mutate = JOBS["gpu-mutation"]["steps"][-2]

    assert mutate["run"] == "uv run --frozen python -m scripts.quality gate mutation"
    assert "if" not in mutate  # left out by no condition: with no change in app/ the gate reports SKIP by itself
    assert "MUTATION_TARGETS" not in TEXT  # a list of modules would win over the scope of the gate: whole modules
    assert int(mutate["env"]["MUTATION_TIMEOUT_S"]) <= 4 * 3600  # inside the 300 minutes of the job, with its set-up and the retries


def test_the_matrix_job_runs_the_gate_by_name_in_one_step_that_no_condition_can_leave_out():
    """The jobs after it need it: a job or a step that a condition leaves out is not a pass, it is a release that goes on unchecked."""
    job = JOBS["gpu-model-matrix"]
    (matrix,) = [step for step in job["steps"] if "scripts.quality gate" in step.get("run", "")]

    assert matrix["run"] == "uv run --frozen python -m scripts.quality gate model-matrix"
    assert "if" not in matrix
    assert _normalized(job["if"]) == CONDITION
    assert "model" not in job["if"]  # the gate decides whether the models changed; the job always runs
    assert "continue-on-error" not in job


def test_only_the_input_of_a_run_by_hand_forces_the_matrix_and_a_tag_push_never_does():
    matrix = JOBS["gpu-model-matrix"]["steps"][-2]
    inputs = TRIGGERS["workflow_dispatch"]["inputs"]

    assert inputs == {"model_matrix": {
        "description": inputs["model_matrix"]["description"], "type": "boolean", "default": False,
    }}
    assert matrix["env"] == {model_matrix.FORCE_NAME: FORCE}
    assert FORCE.startswith("${{ github.event_name == 'workflow_dispatch' && ")  # a tag push has no input and stays at '0'
    assert [e for e in re.findall(r"\$\{\{.*?\}\}", TEXT) if "inputs." in e] == [FORCE]  # no other expression reads an input
    assert model_matrix.FORCE_NAME not in " ".join(_gpu_text(name) for name in GPU_JOBS if name != "gpu-model-matrix")


def test_the_script_that_names_the_previous_release_only_reads_git_and_writes_one_variable():
    text = PREVIOUS_RELEASE.read_text(encoding="utf-8")
    lines = text.splitlines()

    assert lines[0] == "#!/usr/bin/env bash"
    assert "set -euo pipefail" in lines[:8]
    assert os.access(PREVIOUS_RELEASE, os.X_OK)
    assert not re.search(r"docker|podman|curl|wget|secrets|token|\bgh\b|git (fetch|pull|push|clone)", text, re.IGNORECASE)
    assert text.count('>> "${GITHUB_ENV}"') == 1


# The step that names the previous release, run on a scratch repository: the one part of the two jobs that is a script.
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org",
}
BASH = shutil.which("bash") or "/usr/bin/bash"


def _git(repo, *args):
    done = subprocess.run(  # noqa: S603 - git with the arguments of the test
        ["git", *args], cwd=repo, env={**os.environ, **GIT_ENV}, check=True, capture_output=True, text=True,  # noqa: S607
    )
    return done.stdout.strip()


def _scratch(tmp_path, tags):
    """A repository with one commit per tag (in the order given), plus one commit after the last, as the tip of main."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    commits = {}
    for tag in [*tags, None]:
        _git(repo, "commit", "-q", "--allow-empty", "-m", tag or "tip")
        if tag:
            _git(repo, "tag", tag)
        commits[tag] = _git(repo, "rev-parse", "HEAD")
    return repo, commits


def _base(repo, ref_type, ref_name, variable="MUTATION_BASE"):
    """What the script writes to ``GITHUB_ENV`` for a run of that ref, and what it says."""
    environment = repo.parent / "github_env"
    environment.write_text("", encoding="utf-8")
    done = subprocess.run(  # noqa: S603 - bash with the script of the repository, over a scratch repository
        [BASH, str(PREVIOUS_RELEASE), variable], cwd=repo, check=False, capture_output=True, text=True,
        env={**os.environ, **GIT_ENV, "GITHUB_REF_TYPE": ref_type, "GITHUB_REF_NAME": ref_name, "GITHUB_ENV": str(environment)},
    )
    assert done.returncode == 0, done.stderr
    return environment.read_text(encoding="utf-8"), done.stdout


def test_a_tag_is_mutated_since_the_release_before_it_in_version_order(tmp_path):
    repo, commits = _scratch(tmp_path, ["v0.9.0", "v1.0.0", "v1.0.2", "v1.0.10", "v1.1.0", "v1.2.0rc1"])

    written, said = _base(repo, "tag", "v1.1.0")

    assert written == f"MUTATION_BASE={commits['v1.0.10']}\n"  # 1.0.10 is above 1.0.2, and a release candidate is no release
    assert "the release before this one is v1.0.10" in said


def test_the_first_tag_after_a_release_candidate_is_mutated_since_the_last_release_not_the_candidate(tmp_path):
    repo, commits = _scratch(tmp_path, ["v1.0.0", "v1.1.0rc1"])
    _git(repo, "tag", "v1.1.0")

    written, _ = _base(repo, "tag", "v1.1.0")

    assert written == f"MUTATION_BASE={commits['v1.0.0']}\n"


def test_a_run_of_main_by_hand_is_mutated_since_the_latest_release(tmp_path):
    repo, commits = _scratch(tmp_path, ["v1.0.0", "v1.1.0", "v1.0.5"])

    written, _ = _base(repo, "branch", "main")

    assert written == f"MUTATION_BASE={commits['v1.1.0']}\n"


@pytest.mark.parametrize(("tags", "ref_type", "ref_name"), [
    (["v1.0.0"], "tag", "v1.0.0"),  # the first release has no release before it
    ([], "branch", "main"),  # nor does a dry run of a repository with no release
    (["v1.0.0rc1"], "branch", "main"),  # a candidate is no release
])
def test_with_no_earlier_release_the_gate_keeps_its_own_base(tmp_path, tags, ref_type, ref_name):
    repo, _ = _scratch(tmp_path, tags)

    written, said = _base(repo, ref_type, ref_name)

    assert written == ""  # MUTATION_BASE stays unset: scripts/quality/testing.py does what it does without a base
    assert "no earlier release tag" in said


def test_the_matrix_and_the_mutation_run_get_the_same_commit_under_the_name_each_gate_reads(tmp_path):
    repo, commits = _scratch(tmp_path, ["v1.0.0", "v1.1.0"])

    for name, variable in BASE_VARIABLES.items():
        written, _ = _base(repo, "tag", "v1.1.0", variable)

        assert written == f"{variable}={commits['v1.0.0']}\n", name


@pytest.mark.parametrize("variable", ["", "lower", "A B", "A;B", "1A", "A=B"])
def test_the_script_refuses_a_name_that_is_no_variable_and_writes_nothing(tmp_path, variable):
    repo, _ = _scratch(tmp_path, ["v1.0.0", "v1.1.0"])
    environment = tmp_path / "github_env"
    environment.write_text("", encoding="utf-8")

    done = subprocess.run(  # noqa: S603 - bash with the script of the repository, over a scratch repository
        [BASH, str(PREVIOUS_RELEASE), variable], cwd=repo, check=False, capture_output=True, text=True,
        env={**os.environ, **GIT_ENV, "GITHUB_REF_TYPE": "tag", "GITHUB_REF_NAME": "v1.1.0", "GITHUB_ENV": str(environment)},
    )

    assert done.returncode == 2
    assert "usage: previous-release.sh VARIABLE" in done.stderr
    assert environment.read_text(encoding="utf-8") == ""


def test_no_job_after_the_gpu_jobs_is_left_without_them():
    """The build, the release and the upload each wait for the job before them, so a failed or left-out GPU job stops all three."""
    after = list(ALL_JOBS)[list(ALL_JOBS).index("gpu-mutation") + 1:]

    assert after == ["build", "github-release", "publish"]
    assert [ALL_JOBS[name]["needs"] for name in after] == ["gpu-mutation", "build", "github-release"]
