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
Commits and pushes are gated by `.githooks/` (enable with `uv run python -m scripts.quality install`). Gates run one at
a time and the first failure stops the stage; no stage needs a GPU or Docker:
- `pre-commit`: ruff, import-linter, bandit, vulture, radon cc/mi, code-caps, shellcheck, actionlint, reuse.
- `pre-push`: the same over the whole project, then mypy.
- `release` (what `release.yml` runs before it builds): the same as `pre-commit`, then semgrep, mypy, pylint,
  architecture, package, wheel, sbom, trivy, malware, vex.

The hooks hold only quick gates. semgrep, pylint and the architecture tests are too slow for them: `ci.yml` runs them on
every pull request into `main`.

The other gates (snapshots, tests-fast, tests, e2e-qdrant, coverage, memray, model-matrix, qodana, mutation) are in no hook
stage: run them with `uv run python -m scripts.quality gate <name>` on a machine with a GPU. A release runs the heavy ones
itself, strictly one after the other and stopping at the first failure: `tests`, `coverage`, `memray`, `model-matrix` (only when
a file of the models changed since the previous release) and `mutation` in `release.yml`, on the self-hosted GPU runner, and
`qodana` and `e2e-qdrant` (they need Docker, Qodana a secret too) in
`scripts/release.sh tag`, before the tag exists ([docs/release.md](docs/release.md)). How to run or bypass single gates is in
[docs/quality-gates.md](docs/quality-gates.md). Run `uv run python -m scripts.quality stage pre-commit` before committing; do
not weaken a threshold to make a gate pass, fix the code or justify the exception. Commit before pushing: the gates test the
working tree.

Every check that guards this project is a named gate in `scripts/quality/registry.py`. A new check is added as a gate and
to a stage or to a job of `release.yml`, with its tool pinned in the `dev` group; it is never only a manual command or a
step of the workflow.

`.github/workflows/release.yml` is the release workflow: a tag `v<version>` (or a manual dry run of `main`) runs, one job after
the other, `checks` on a hosted runner, `gpu-tests`, `gpu-model-matrix` and `gpu-mutation` on the self-hosted GPU runner
([docs/ci-runner.md](docs/ci-runner.md)), then the build, the GitHub release and the upload to PyPI
([docs/release.md](docs/release.md)). On a pull request into `main`, `ci.yml` runs the
gates `semgrep`, `pylint` and `architecture` (never on the GPU runner), and `pr-agent.yml` the review; there is no Dependabot. Exactly those
three jobs use the runner, and only for a tag push or a run of `main` by hand: with a read-only token, no secret, no Docker or
container, and every action pinned to a commit. `gpu-model-matrix` is never left out by a condition (that would leave out every
job after it): its gate reports `SKIP` when no file of the models changed since the previous release, and the job passes.
A run of `main` by hand has the input `model_matrix` that makes the gate run whatever changed. `tests/architecture/test_workflows.py` and
`tests/architecture/test_gpu_release_jobs.py` hold these rules; never add a second self-hosted job, workflow or label, a
schedule, `pull_request`, `pull_request_target` or `workflow_run`, or a condition that lets anything else reach the runner. Never
put a secret in a workflow or a repository secret.

## Branches
- `main` is the only long-lived branch. Start every branch from `main`; it comes back only by a pull request into `main`.
- The live server runs `main`.
- Releases are tagged on `main` only, with `scripts/release.sh` ([docs/release.md](docs/release.md)), when the owner says so.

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
