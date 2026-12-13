# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""The one workflow that runs on the self-hosted runner, and everything that decides who can run code there.

The runner is a PC of the maintainer with the LAN around it, and the repository is public. The rule this file enforces replaces
"never add a self-hosted runner": there is exactly one self-hosted workflow, ``gpu-ci.yml``, with fixed labels; it runs
only on events that need write access to this repository (a push to ``dev``, ``staging`` or ``main``, a pull request from
a branch of this repository, a Dependabot pull request the maintainer labelled); it holds a read-only token and no secret, it
starts no container, it is never scheduled, and it calls only the gates that need the GPU. Any change that widens one of
these fails here, and the pull request that makes it has to say why (docs/ci-runner.md, "Who can run code on the runner").
"""

import re
from pathlib import Path

import pytest
import yaml

from scripts.quality import registry

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
WORKFLOWS = sorted(WORKFLOWS_DIR.glob("*.yml"))
GPU_WORKFLOW = WORKFLOWS_DIR / "gpu-ci.yml"

LABELS = ["self-hosted", "linux", "gpu"]
BRANCHES = ["dev", "staging", "main"]
# The check names that a ruleset requires (docs/ci-runner.md, "Required checks"): a job renamed here breaks the ruleset.
JOB_NAMES = {"gpu-gates": "gpu gates (tests, coverage, memory)", "gpu-mutation": "gpu mutation (changed modules)"}
# What the runner may ask scripts.quality for: the gates that need the GPU and a real Qdrant. The static gates run on hosted CI.
GPU_GATES = {"tests", "coverage", "memray", "mutation"}
GATE_COMMAND = re.compile(r"scripts\.quality\s+gate\s+([\w-]+)")
ALLOWED_COMMANDS = (
    re.compile(r"uv run --frozen python -m scripts\.quality gate [\w-]+"),
    re.compile(r"uv sync --locked --all-extras --dev"),
    re.compile(r"python3 -m scripts\.runner\.preflight"),
    re.compile(r"python3 -m scripts\.runner\.qdrant_node (start|stop)"),
    re.compile(r"python3 -m scripts\.quality\.changes"),  # standard library only: leaves a run of documents short
)
# Every condition that keeps a stranger's code off the runner; the same text is on every job.
# The extra condition of the mutation job: the base branch of a pull request, or the branch of a push, is dev.
DEV_ONLY = "(github.event.pull_request.base.ref || github.ref_name) == 'dev'"
GUARDS = (
    "github.event_name == 'push'",
    "github.event.pull_request.head.repo.full_name == github.repository",
    "github.event.pull_request.user.login != 'dependabot[bot]'",
    "contains(github.event.pull_request.labels.*.name, 'run-gpu')",
    "github.event.label.name == 'run-gpu'",
)


def _load(path):
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["triggers"] = document.get("on", document.get(True))  # YAML reads a bare `on` as the boolean True
    return document


GPU = _load(GPU_WORKFLOW)
JOBS = GPU["jobs"]
JOB_IDS = sorted(JOBS)


def _self_hosted(runs_on):
    """True for any runner that is not a hosted Ubuntu one (a list of labels, a group, a matrix expression)."""
    return runs_on is not None and not (isinstance(runs_on, str) and re.fullmatch(r"ubuntu-[\w.-]+", runs_on))


def _commands(job):
    return [step["run"].strip() for step in job["steps"] if "run" in step]


def _normalized(condition):
    return " ".join(str(condition).split())


def test_exactly_one_workflow_runs_on_a_self_hosted_runner_and_it_is_gpu_ci():
    on_self_hosted = {
        path.name for path in WORKFLOWS for job in _load(path)["jobs"].values() if _self_hosted(job.get("runs-on"))
    }
    mentioning = {path.name for path in WORKFLOWS if "self-hosted" in path.read_text(encoding="utf-8")}

    assert on_self_hosted == {"gpu-ci.yml"}
    assert mentioning == {"gpu-ci.yml"}  # no other workflow so much as names the label


def test_the_jobs_are_the_two_that_a_ruleset_requires_under_their_check_names():
    assert set(JOBS) == set(JOB_NAMES)
    assert {job_id: job["name"] for job_id, job in JOBS.items()} == JOB_NAMES
    assert JOBS["gpu-mutation"]["needs"] == ["gpu-gates"]


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_every_job_runs_on_the_fixed_labels_of_the_runner(job_id):
    assert JOBS[job_id]["runs-on"] == LABELS


def test_the_runner_is_registered_with_the_label_that_the_workflow_asks_for():
    installer = (ROOT / "scripts" / "runner" / "install-runner.sh").read_text(encoding="utf-8")

    assert f'LABEL="{LABELS[-1]}"' in installer
    assert 'RUNNER_NAME="pcgio-gpu"' in installer  # the name of the runner, which is not a label


def test_it_runs_on_a_push_to_dev_staging_and_main_and_on_pull_requests_into_them_and_on_nothing_else():
    triggers = GPU["triggers"]

    assert set(triggers) == {"push", "pull_request"}
    assert triggers["push"] == {"branches": BRANCHES}
    assert triggers["pull_request"]["branches"] == BRANCHES
    assert set(triggers["pull_request"]["types"]) == {"opened", "synchronize", "reopened", "labeled"}


def test_it_never_uses_the_triggers_that_run_the_code_of_a_fork_or_run_by_themselves():
    text = GPU_WORKFLOW.read_text(encoding="utf-8")

    for name in ("pull_request_target", "workflow_run", "schedule", "workflow_dispatch", "repository_dispatch", "issue_comment"):
        assert name not in GPU["triggers"], name
    assert not re.search(r"^\s*(pull_request_target|workflow_run|schedule)\s*:", text, re.MULTILINE)


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_every_job_keeps_the_code_of_forks_and_of_unreviewed_dependency_updates_off_the_runner(job_id):
    condition = _normalized(JOBS[job_id]["if"])

    for guard in GUARDS:
        assert guard in condition, f"{job_id}: the condition lacks {guard!r}"


def test_the_mutation_job_has_the_condition_of_the_gates_job_and_only_adds_that_it_runs_for_dev():
    gates = _normalized(JOBS["gpu-gates"]["if"])

    assert _normalized(JOBS["gpu-mutation"]["if"]) == f"({gates}) && {DEV_ONLY}"


def test_the_mutation_job_is_left_out_for_a_promotion_into_staging_or_main_and_the_gates_job_is_not():
    # A job left out by its condition counts as passed for the ruleset that requires its check; the gates job has no such clause.
    assert DEV_ONLY not in _normalized(JOBS["gpu-gates"]["if"])
    assert "'staging'" not in _normalized(JOBS["gpu-mutation"]["if"])
    assert "'main'" not in _normalized(JOBS["gpu-mutation"]["if"])


def test_the_token_is_read_only_and_no_job_asks_for_more_or_for_a_secret():
    text = GPU_WORKFLOW.read_text(encoding="utf-8")

    assert GPU["permissions"] == {"contents": "read"}
    assert not any("permissions" in job for job in JOBS.values())
    assert "secrets." not in text
    assert "AXIMEM_TEST_QDRANT_API_KEY" not in text  # the key is in the environment file of the runner, not in a workflow
    assert "defaults" not in GPU
    assert GPU.get("env", {}) == {"TAR_OPTIONS": "--no-same-owner"}  # the one variable: tar cannot map owners in the job's namespace
    assert not any("env" in job for job in JOBS.values())
    assert "id-token" not in text


def test_runs_queue_by_ref_and_are_never_cancelled():
    concurrency = GPU["concurrency"]

    assert concurrency["cancel-in-progress"] is False
    assert "github.workflow" in concurrency["group"]
    assert "github.ref" in concurrency["group"]


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_no_job_starts_a_container_a_service_or_docker(job_id):
    job = JOBS[job_id]
    words = " ".join(f"{step.get('name', '')} {step.get('uses', '')} {step.get('run', '')}" for step in job["steps"])

    assert not {"container", "services"} & set(job)
    assert not re.search(r"docker|podman|\bcontainer\b|tests/cluster|-m\s+cluster", words, re.IGNORECASE)


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_every_job_ends_by_itself_in_a_bounded_time(job_id):
    assert JOBS[job_id]["timeout-minutes"] in range(1, 481)


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_every_checkout_forgets_the_token_so_that_the_code_under_test_cannot_push(job_id):
    checkouts = [step for step in JOBS[job_id]["steps"] if str(step.get("uses", "")).startswith("actions/checkout@")]

    assert len(checkouts) == 1
    assert checkouts[0]["with"]["persist-credentials"] is False
    assert JOBS[job_id]["steps"][0] is checkouts[0]


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_every_command_is_one_of_a_few_known_shapes(job_id):
    """A new `run:` line on the runner is a decision: it has to be added here, with the reason, in the same pull request."""
    for command in _commands(JOBS[job_id]):
        if "\n" in command:
            continue  # the step that names the modules to mutate; held by its own test
        assert any(shape.fullmatch(command) for shape in ALLOWED_COMMANDS), command


def test_the_workflow_calls_only_gates_that_need_the_gpu_and_leaves_the_static_ones_to_hosted_ci():
    named = {gate for job in JOBS.values() for command in _commands(job) for gate in GATE_COMMAND.findall(command)}
    hosted = {gate for group in registry.STAGES["ci"] for gate in group}

    assert named == GPU_GATES
    assert set(registry.GATES) >= GPU_GATES
    assert not GPU_GATES & hosted
    assert "e2e-qdrant" not in named  # the cluster suite stops and starts Qdrant nodes: it is the manual promotion stage


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_the_preflight_comes_before_anything_is_installed_and_the_install_before_the_gates(job_id):
    commands = _commands(JOBS[job_id])
    gates = [index for index, command in enumerate(commands) if "scripts.quality gate" in command]

    assert commands[:2] == ["python3 -m scripts.quality.changes", "python3 -m scripts.runner.preflight"]
    assert commands.index("uv sync --locked --all-extras --dev") < min(gates)


def test_the_mutation_job_names_the_base_of_the_event_and_runs_only_when_a_module_of_app_changed():
    steps = {step["name"]: step for step in JOBS["gpu-mutation"]["steps"]}
    pick = steps["Name the modules that the change touches"]
    mutate = steps["Run mutation testing on the changed functions"]

    assert "github.event.pull_request.base.sha" in pick["env"]["BASE_SHA"]
    assert "MUTATION_BASE=" in pick["run"]
    assert "MUTATION_TARGETS" not in pick["run"]  # a list of modules would win over the scope of the gate: whole modules
    assert mutate["if"] == "env.MUTATION_BASE != ''"
    assert "MUTATION_TARGETS" not in mutate.get("env", {})
    assert int(mutate["env"]["MUTATION_TIMEOUT_S"]) <= 6 * 3600
    assert JOBS["gpu-mutation"]["steps"][0]["with"]["fetch-depth"] == 0


def test_the_workflow_asks_for_no_other_action_than_the_three_that_it_needs():
    uses = {step["uses"].split("@")[0] for job in JOBS.values() for step in job["steps"] if "uses" in step}

    assert uses == {"actions/checkout", "astral-sh/setup-uv"}


def _steps_running(steps, command):
    return [step for step in steps if step.get("run", "").strip() == command]


@pytest.mark.parametrize("job_id", JOB_IDS)
def test_every_job_runs_its_gates_against_a_node_of_its_own_and_stops_it_whatever_happens(job_id):
    steps = JOBS[job_id]["steps"]
    starts = _steps_running(steps, "python3 -m scripts.runner.qdrant_node start")
    stops = _steps_running(steps, "python3 -m scripts.runner.qdrant_node stop")
    install = _steps_running(steps, "uv sync --locked --all-extras --dev")
    gates = [step for step in steps if "scripts.quality gate" in step.get("run", "")]

    assert len(starts) == len(stops) == 1
    assert steps.index(install[0]) < steps.index(starts[0]) < min(steps.index(gate) for gate in gates)
    assert stops[0]["if"] == "always()"
    assert steps[-1] is stops[0]  # after the last gate: no gate runs without its node, and the node never outlives them


def test_no_job_is_given_the_address_or_the_key_of_the_cluster_of_the_lan():
    text = GPU_WORKFLOW.read_text(encoding="utf-8")

    assert "qdrant.gio.lan" not in text
    assert "AXIMEM_TEST_QDRANT" not in text  # the node of the job writes both settings itself, through the environment file
