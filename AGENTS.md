# Aximem Development Guide

## Architecture

Before changing code or reasoning about this repository's architecture, read the
[architecture overview](architecture.md).

Consult the [detailed class map](docs/assets/mycelium_class_diagram.md) only as needed,
using the overview's reading advisories. Do not load the entire map into context by default.

After major code changes, check whether the architecture diagram or explanations are still
accurate and update them if needed. Small changes do not require diagram regeneration.
Preserve reviewed explanations that remain accurate. Keep the overview at most 500 lines;
it has no column-width limit, including Mermaid statements.

Mycelium is optional tooling, not a prerequisite for contributing or updating the overview.
Its [architecture skill][mycelium-architecture] and [map-generation skill][mycelium-mermaid]
are available in [ScottRBK/mycelium][mycelium] if useful. If refreshing the generated backup,
use fresh analysis, keep the JSON outside the repository, and export full detail with
`--max-classes 1000`, `--test-path tests`, and `--test-path test_harness/runs`.

[mycelium]: https://github.com/ScottRBK/mycelium
[mycelium-architecture]:
  https://github.com/ScottRBK/mycelium/blob/master/skills/mycelium-architecture/SKILL.md
[mycelium-mermaid]:
  https://github.com/ScottRBK/mycelium/blob/master/skills/mycelium-mermaid/SKILL.md

Layered architecture:
 routes -> services -> protocols -> repositories/adapters 
No pollution of service layer with integration/implementation details

Run `uv run pytest tests/architecture/` to check and prove the agreed import boundaries.

## Testing Philosophy
We focus on **integration and E2E tests** over unit tests. Tests should cover critical workflows without exhaustive edge case coverage.

Aim for each test to finish in under 15 seconds; this is advisory, with no enforced timing checks.

The integration and end-to-end suites run the real TensorRT embedder and reranker, so they need an
NVIDIA GPU (driver R580 or newer, see [docs/gpu-models.md](docs/gpu-models.md)). There is no CPU path, test-only
embedder, stub reranker or skip: each suite ends the pytest run with exit code 2 and the cause when the GPU is
unusable. The session fixtures `tensorrt_embedder` and `tensorrt_reranker` (`tests/conftest.py`) return the
production adapters.

### Integration Tests
**Location**: `tests/integration/`
**Purpose**: Test business logic on the production Qdrant repository (a real Qdrant node in Docker, the real TensorRT
models); only HTTP I/O to remote providers and servers is stubbed. There is no in-memory repository or embedding stub.
**Run locally**:
```bash
uv run pytest tests/integration/
```
These tests share one Qdrant container per test process and keep apart by a tenant of their own. They form the bulk of
our test suite and catch 90% of issues.

### End-to-End Tests

#### Qdrant E2E Tests
**Location**: `tests/e2e/`
**Purpose**: Test complete stack with a real Qdrant node
**Requirements**: Docker; `tests/qdrant_support.py` starts a Qdrant container on a random loopback port with an API
key and removes it at the end of the run, and ends the run at once when it cannot (it never skips)
**Run locally**:
```bash
uv run pytest tests/e2e/
```
#### Cluster E2E Tests
**Location**: `tests/cluster/` (marker `cluster`, never selected by default)
**Purpose**: Test a three-node Qdrant cluster (replication, failover, concurrent writers, per-node equality)
**Run locally**: `uv run python -m scripts.quality gate e2e-qdrant` (or `uv run pytest -m cluster`)

Docker is only a test dependency. The project has no container deployment: it runs natively (`uv run main.py`).


## Quality gates
Commits and pushes are gated by `.githooks/` (enable with `uv run python -m scripts.quality install`).
The pipeline (ruff, import-linter, bandit, semgrep, shellcheck, actionlint, reuse, vulture, radon cc/mi, code-caps, mypy, pylint,
the architecture tests, the package and wheel checks, snapshot
tests, coverage at 100%, Qdrant e2e, memray, trivy, malware, vex, sbom, Qodana, mutmut)
and how to run or bypass single gates is documented in
[docs/quality-gates.md](docs/quality-gates.md). Run `uv run python -m scripts.quality stage pre-commit`
before committing; do not weaken a threshold to make a gate pass, fix the code or justify the exception.

Every check that guards this project is a named gate in `scripts/quality/registry.py` that a hook stage runs
(`pre-commit` and `pre-push` call `python -m scripts.quality stage <name>`). A new check is added as a gate and to a
stage, with its tool pinned in the `dev` group; it is never only a manual command, a step of a workflow or a line of a
script that no hook reaches. Two analysis services exist only on GitHub and have no local equivalent: `scorecard.yml`
(OpenSSF Scorecard) and `codeql.yml` (CodeQL). They publish a report, are not quality gates, and are the narrow exception
to "a check is never only a step of a workflow"; `tests/architecture/test_workflows.py` fixes their names.

The `pre-push` hook is the GPU gate. Hosted CI has no GPU, so GitHub Actions runs on hosted runners only
the static gates (ruff, import-linter, bandit, semgrep, shellcheck, actionlint, reuse, vulture, radon, code-caps, mypy, pylint, trivy, malware, vex), the
architecture tests and the package and wheel gates, each called by its gate name, the same name the hooks run. Everything that needs the NVIDIA GPU, Docker or a real Qdrant (tests, e2e, the cluster suite, coverage,
memray, Qodana, mutation) runs in `pre-push` on the developer machine, where a missing GPU or Docker daemon fails the
push instead of skipping a gate. Commit before pushing: the gates test the working tree.

One workflow is the exception, and only this one: `.github/workflows/gpu-ci.yml` runs the GPU gates (`tests`,
`coverage`, `memray`, `mutation`) on the **self-hosted runner** of the owner's GPU machine, and reports the checks
`gpu gates (tests, coverage, memory)` and `gpu mutation (changed modules)` ([docs/ci-runner.md](docs/ci-runner.md)). The runner is a
PC with the owner's LAN around it and the repository is public, so the rule is narrow and a test holds each part of it:
exactly one self-hosted workflow, the labels `[self-hosted, linux, gpu]`, only a push to `dev`, `staging` or `main` and a
pull request whose head is a branch **of this repository** (a Dependabot one only with the label `run-gpu`), a read-only token
and no secret, actions pinned by commit, no Docker or container. Never add a second self-hosted workflow or label, a schedule,
`pull_request_target`, `workflow_run`, a GPU or Docker job to a hosted workflow, or a condition that lets a fork or an unlabelled
dependency update reach the runner (`tests/architecture/test_workflows.py` and `tests/architecture/test_gpu_ci_workflow.py` fail on
it). Each job starts a Qdrant node of its own on loopback (`scripts/runner/qdrant_node.py`); no job touches the cluster of the LAN. Never put a Qdrant key in a workflow or a repository secret.

## Branches
- Start every branch from `dev`, and open every PR into `dev`.
- `staging` and `main` change only through the promotion PRs `dev -> staging` and `staging -> main`, opened when the
  owner says so. No agent promotes on its own.
- Never open a feature PR into `staging` or `main`.
- The live server runs `main`; `staging` is tested on its own instance before it is promoted.
- Releases are tagged on `main` only ([docs/release.md](docs/release.md)).

## Changelog
Every commit that changes behaviour updates [CHANGELOG.md](CHANGELOG.md) and
[docs/changes-from-forgetful.md](docs/changes-from-forgetful.md) in the same commit. Behaviour means anything a
user, an MCP client or an operator can see: tools, REST routes, settings, schema and migrations, dependencies,
supported platforms and the quality gates. Move the matching planned entry to its section and mark it Done, or
add a new entry with the reason for the change. A commit cannot name its own hash, so the next commit that
touches these files adds it. Refactors, test-only and typo commits need no entry.

## Private references
Some names must never appear in this repository: not in code, comments, docs, tests, fixtures, settings,
commit messages or pull request text. The list is local to each clone (`.git/info/denylist`, untracked) and the
hooks enforce it. If a hook refuses a commit or push, remove the term; never bypass the guard. Do not copy
names from files outside this repository into anything you write here: describe the behaviour instead.

## Secrets of the gates
`QODANA_TOKEN` comes from Infisical when the machine has the `INFISICAL_*` connection (environment, `.env`, or the `.env` of the main
working tree, so a worktree needs none), else from the environment or the git-ignored `.env`; a connection that is set but unusable
fails the `qodana` gate with the cause ([docs/quality-gates.md](docs/quality-gates.md), "Secrets"). Nothing else of the gates reads Infisical.

## Linting
Ensure that you run ruff following any changes and address any issues raised
```bash
uv run python -m scripts.quality gate ruff
```

**Note**: Ruff UP006 rule enforces Python 3.14 built-in generics (`list` instead of `typing.List`, `dict` instead of `typing.Dict`, etc.). This catches legacy type hint syntax automatically.

## Skills 
The solution has a [catalogue of skills](./skills/) that is used to help drive agent behaviour, 
whenever adding or modifying behaviour around tools or the system, you should look to review these 
and consider whether these need updating as part of the changes you have made to the solution as well.
