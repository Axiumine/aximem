# Quality gates

Every check below runs from one orchestrator, `scripts/quality` (`python -m scripts.quality`),
so Git hooks, CI and a developer shell execute identical commands. Tool versions are pinned in
`pyproject.toml` (`dev` dependency group, locked in `uv.lock`); semgrep, trivy and Qodana run
isolated because their dependency trees conflict with the application pins.

**Every check is a gate, and every gate runs from a hook.** A check that guards the project is a named gate in
`scripts/quality/registry.py`, and the `pre-commit` and `pre-push` hooks reach it through `stage <name>`. None
exists only as a command to remember, as a step of a workflow or as a line of a script that no hook runs. A new check
is added as a gate, with its tool pinned in the `dev` group, and to a stage in the same change. The flake defines no
check of its own (see [Nix](nix.md)): `.githooks/` is the only mechanism. The narrow exception is the two analysis
services that exist only on GitHub and have no local equivalent, OpenSSF Scorecard (`scorecard.yml`) and CodeQL
(`codeql.yml`): they publish a report, are not gates, and `tests/architecture/test_workflows.py` fixes their names.

The checks of a release (tag shape, digests, cosign identity, the release guard) are not run by every hook, on purpose:
they need a release and its signed files, so `scripts/release-pypi.sh` and the release workflows run them,
with their code covered by the release tests that `tests` runs.

**Where they run.** Hosted CI has no GPU, so on hosted runners it runs only the gates that
need neither a GPU nor Docker (the static gates, trivy, malware, vex, the architecture tests, the package and the wheel), and it
runs them by their gate names: it adds nothing the hooks do not run. Everything that runs the real TensorRT embedder
and reranker or a real Qdrant (tests, the Qdrant cluster suite, coverage, memory budgets, the model matrix, Qodana, mutation) runs on the
developer machine, in the `pre-push` Git hook; and `tests`, `coverage`, `memray` and `mutation` also run in
`gpu-ci.yml`, on the one self-hosted runner of the owner's GPU machine ([docs/ci-runner.md](ci-runner.md)). See
[Where the gates run](#where-the-gates-run).

```bash
uv sync --locked --all-extras --dev          # install the toolchain
uv run python -m scripts.quality install     # enable .githooks/ (sets core.hooksPath)
uv run python -m scripts.quality list        # gates and stage pipelines
uv run python -m scripts.quality gate mypy   # run one gate on the whole project
uv run python -m scripts.quality gate ruff --staged
uv run python -m scripts.quality gate ruff --files app/bootstrap.py main.py
uv run python -m scripts.quality stage pre-commit   # what the pre-commit hook runs
uv run python -m scripts.quality wheel-check dist   # the checks of the wheel gate, on a dist/ built elsewhere
uv run python -m scripts.quality uninstall   # unset core.hooksPath
```

The `dev` group also holds the command-line tools of the `shellcheck`, `actionlint`, `reuse` and `wheel` gates (`shellcheck-py`,
`actionlint-py`, `reuse`, `twine`, `check-wheel-contents`), so the sync above installs them and the gates take them from the
environment, never from a global install or from `uvx`: a hand run and the hook use the same version. Sync the project
environment with `--all-extras --dev` and without `--no-install-package`: the hosted workflows leave out
`tensorrt-cu13-libs` (3.8 GB that no hosted check loads), but a sync of `.venv` that does would remove the GPU libraries.
The hooks run `uv run --frozen`, which syncs a newly pinned tool into `.venv` the first time and keeps the rest.

Python 3.14 is the only supported version (`requires-python = ">=3.14"`, classifier 3.14,
`.python-version` 3.14). The gates and the CI workflows described below all run on 3.14, and the
mypy, pylint and ruff targets are 3.14.

## Hooks

`install` makes every file in `.githooks/` executable and sets `core.hooksPath` to `.githooks` in the
repository's Git config (shared by all worktrees of the clone). The hooks call
`uv run --frozen python -m scripts.quality stage <name>` (`pre-commit` and `pre-push`), so `uv` must be on `PATH` and the environment
synced as above.

| Hook | Runs | Blocks |
|---|---|---|
| `pre-commit` | stage `pre-commit` on the staged files, and `denylist-check` | yes |
| `pre-push` | stage `pre-push` on the whole project, and `denylist-check`: the one place that runs the GPU, Docker and Qdrant gates. It gates the pushed commit only when that is the checked-out `HEAD` (the gates read the working tree), so a push of any other commit is refused and not passed unchecked; deleting a remote ref has nothing to check and goes through | yes |
| `commit-msg` | commit message format: `[🤖 ]<type>(<scope>): <subject>`, types feat/fix/chore/docs/refactor/test/perf/ci/build, subject <=150 chars, body <=10 lines, no AI attribution trailers; skip once with `SKIP=commit-msg` or `--no-verify`. The message goes through `denylist-check` first, which `SKIP=commit-msg` does not skip | yes |
| `denylist-check` | called by `pre-commit` (staged file names and added lines), `commit-msg` (the message) and `pre-push` (every unpushed commit); refuses any match with `.git/info/denylist` | yes |

`denylist-check` keeps terms that must not appear in the repository out of it. The terms live in
`.git/info/denylist` (one extended regular expression per line, matched case-insensitively), a file that belongs
to the clone and is never tracked, so no tracked file names them. Without the file, or with a list that has no
term, nothing is checked. The guard never prints a term, and `SKIP` does not bypass it. Each line is its own
pattern (grep takes them one per line, so a line is never merged with its neighbour and keeps its own
back-reference groups). It fails closed, exiting 2 instead of letting everything through, when it cannot do its job:
a path at `.git/info/denylist` that grep cannot read (a directory, a dangling symlink, a file without read
permission), a line that is not a valid expression on its own (an unbalanced parenthesis, a term that ends in a
backslash; the message names the line numbers to fix, never their content, and a line that would only join with its
neighbour into a valid expression still counts as invalid), a `git` or `grep` call that fails, and a missing or
failing `awk`. Every external call is captured on its own, because the status of a pipeline is the status of its
last stage and would hide the failure of an earlier one. Added lines are matched without the diff column, so
`^term` anchors to the line, and a line that begins with `++` is scanned like any other (covered by
`tests/integration/test_denylist_check_hook.py`).

`commit-msg` and `denylist-check` are stage-less: they read the message or the names of the commits, and the guard
must not be bypassable with `SKIP` or `ONLY`, so neither is run by `scripts.quality stage` and neither is part of the
pipeline below. The `shellcheck` gate lints both, and every other hook, with the shell scripts. Comment lines and the `git commit -v` scissors section are stripped
before checking, and merge, revert and `fixup!`/`squash!`/`amend!` commits skip the format check. AI
`Co-Authored-By` trailers and "Generated with" lines are rejected; mark AI-written commits with the `🤖`
subject prefix instead (covered by `tests/integration/test_commit_msg_hook.py`).

## Pipeline

Gates in the same group run in parallel; groups run left to right and the first failing group
stops the stage (cheapest checks first). A gate whose tool or daemon is missing (trivy with neither a binary
nor Docker, semgrep with neither `semgrep`, `uvx` nor Docker, shellcheck, actionlint, twine or check-wheel-contents
absent from the environment, no `uv` for the wheel gate, the cluster suite without Docker, Qodana without
its CLI) **fails** with the cause, so a push that these gates guard cannot pass because the machine cannot run one.
A gate reports `SKIP` only when it has nothing to look at: no staged file of its kind (no staged shell script for
`shellcheck`, no staged workflow for `actionlint`, none that the architecture rules read for `architecture`), mutation when the push changes no `app/` module, or no function in one, and `MUTATION_TARGETS` is not set. A gate that raises instead of returning fails, with the traceback, and the other gates of its
group still report. `SKIP=<gate>` leaves a gate out on purpose: the stage prints a `SKIP` line for every gate that `SKIP` or `ONLY`
left out and ends `OK (N gates left out)`, so a pipeline that was emptied does not look like a passed one.
A name in `SKIP` or `ONLY` that is no gate, and an `ONLY` that selects no gate of the stage, end the run with exit code 2.

**GPU requirement.** Every gate that runs `tests/integration`, `tests/e2e`, `tests/cluster` or `tests/models` (`snapshots`,
`tests-fast`, `tests`, `e2e-qdrant`, `memray`, `model-matrix`, `mutation`) needs an NVIDIA GPU with driver R580 or newer
and about 1.3 GiB of free GPU memory per pytest process with the default largest batches (embedder and reranker, plus the
same again for the standalone test's server process; 4.1 GiB before the largest batch of each engine was a setting, see
[GPU models](gpu-models.md#gpu-memory)); a process that also runs the tests of the XLM-RoBERTa reranker (`BAAI/bge-reranker-base`, built by the `xlmr_reranker` fixture the first time a test asks for it) holds about 1.8 GiB more, 3 GiB in all, which is inside the budget of the preflight (the first such run also fetches the 1.1 GB model into the model cache, as the default models are fetched). The embedder and reranker tests run the real TensorRT engines;
there is no CPU path, no stub and no skip. Each of these suites starts with a preflight that ends the pytest
run with exit code 2 and the cause when no GPU is visible, TensorRT cannot be imported, or `-n` (pytest-xdist) asks
for more pytest workers than the GPU memory holds.

**Qdrant requirement.** The integration and end-to-end suites run on a real Qdrant server, and the cluster suite on clusters of
its own. Which server the first two use:

* **A throwaway node through Docker (the default).** `tests/qdrant_support.py` starts `qdrant/qdrant:v1.20.3` on a random
  loopback port with an API key, once per pytest process, and removes it at the end. The preflight pulls the image when it is
  not local; a run that cannot start it (no Docker, an unreachable registry) ends with exit code 2 and the cause, it never skips.
* **A server that already runs (opt-in).** `AXIMEM_TEST_QDRANT_URL` and `AXIMEM_TEST_QDRANT_API_KEY` name it, both or neither. A
  gate that runs the models (`snapshots`, `tests-fast`, `tests`, `memray`, `model-matrix`, `mutation`) reads them from the process environment first
  and then from the git-ignored `.env` of the checkout (a worktree needs its own), hands them to its pytest runs through their
  environment (never on a command line) and never prints them; one without the other fails the gate and names the missing one. An
  `https` server is given the certificate bundle of the machine (`SSL_CERT_FILE`, unless you set it): httpx trusts the bundle of
  certifi, not the store of the system, and a server on a private network has a certificate from its owner's own authority;
  verification stays on. Use a single node: a cluster behind one address is slow (the GPU/Qdrant selection took 29.6 minutes
  against about 5 on a local node, because every collection a test makes goes through the consensus of three nodes) and 11 tests
  of 5 files cannot pass there (a snapshot is made on one node and the request that downloads, lists or deletes it can reach
  another one, HTTP 404: `test_cli_operator_commands.py` 2, `test_qdrant_pool.py` 1, `tests/e2e/test_backup_restore_e2e.py` 4,
  `tests/e2e/test_storage_backup_and_permissions_e2e.py` 3; and the standalone test, `tests/e2e/test_standalone_e2e.py`, lets its
  server connect to loopback only, by design, so its Qdrant must be on this host).

**A server that already runs may hold other collections** (a shared one does), so a run on it keeps to its own. Every prefix of a
run comes from `unique_prefix()` (`axt` + the start time in hex + 6 random digits, so a leftover says when its run began), and
`tests/qdrant_guard.py` does three things: it refuses, before it is sent, every HTTP request of the process to that server
that names a collection, an alias or a snapshot outside the prefixes the process made, or that changes the cluster
(`tests/integration/test_qdrant_guard.py` proves it, and that no live name is taken for a prefix); it removes at the start of
the run the collections of killed runs whose prefix is older than 12 hours, and nothing else; and it removes the collections of
every prefix of the run at the end. A subprocess that a test starts is not behind that guard; it gets the prefix of its test through
its settings, as before. The cluster suite never uses such a server: it stops, kills and starts nodes, so the `e2e-qdrant` gate clears
the two settings for it and starts its own nodes through Docker (see below). The single node keeps its data in memory (`--tmpfs`), because payload-index creation fsyncs and a slow Docker storage driver turned
each test's setup into seconds; the nodes of the shared cluster use the container disk, since their tests stop and start nodes with their data (the four-node and the second cluster of the restore tests keep theirs in memory, since no test there stops a node).
In a push, `e2e-qdrant` runs only when the push touches the Qdrant layer or the cluster suite (`CLUSTER_INPUTS` in
`scripts/quality/testing.py`: `app/repositories/qdrant/`, `tests/cluster/`, `tests/qdrant_support.py`, `tests/qdrant_guard.py`,
`pyproject.toml`, `uv.lock` and the gate itself); otherwise it reports `SKIP` with that reason (`ONLY=e2e-qdrant` or
`gate e2e-qdrant` runs it anyway). This costs no coverage: measured on 2026-12-09, `tests` and `tests-light` alone cover every line and
branch of `app/` and `main.py` (6,849 statements, 1,536 branches, 100%), so the cluster suite is a second proof of the Qdrant paths and
not the only one. Its 36 test ids split by what they do to the server: 15 stop, kill or start nodes or build clusters of their own
(`test_cluster_failover.py`, 6; `test_cluster_backup_restore_other_clusters.py`, 9) and need Docker; the other 21 only use collections
of their own, but loop over one address per node (per-node equality, writers through every node), which only the Docker cluster of
the gate gives, so all 36 run there.
The cluster suite always starts its own nodes: three for the shared cluster, and a four-node cluster and a second three-node cluster for the restore tests of `tests/cluster/test_cluster_backup_restore_other_clusters.py`. These gates do not report `SKIP` without a GPU or without Docker: The `e2e-qdrant` gate gets 3 hours instead of the 30 every other gate gets (`E2E_QDRANT_TIMEOUT_SECONDS` in `scripts/quality/testing.py`), because the suite starts three clusters and waits for their replicas. The `tests-fast` and `tests` gates get 3 hours as well (`TESTS_TIMEOUT_SECONDS`), because the integration and end-to-end suites take 22 to 29 minutes on the maintainer's machine and a busy machine pushed them past the half hour.
they fail. See
[GPU models](gpu-models.md) for the host requirements. The static gates (ruff, imports, bandit, semgrep,
vulture, radon, code-caps, shellcheck, actionlint, reuse, mypy, pylint), `tests/architecture`, `package` and `wheel` need no GPU.

| Stage | Pipeline |
|---|---|
| `pre-commit` (staged files) | ruff, imports, bandit, semgrep, vulture, radon-cc, radon-mi, code-caps, shellcheck, actionlint, reuse → mypy, pylint, architecture, package, malware, vex → snapshots, tests-fast |
| `pre-push` (whole project) | ruff, imports, bandit, semgrep, vulture, radon-cc, radon-mi, code-caps, shellcheck, actionlint, reuse, trivy, malware, vex → mypy, pylint, architecture, package, wheel → sbom → tests, e2e-qdrant, qodana → coverage, memray → model-matrix → mutation |
| `ci` (the gates hosted CI runs) | ruff, imports, bandit, semgrep, vulture, radon-cc, radon-mi, code-caps, shellcheck, actionlint, reuse, trivy, malware, vex → mypy, pylint, architecture, package, wheel |

`pre-push` puts the cheap gates first (trivy needs a few seconds and the network, the suites need minutes), so a
finding there refuses the push before the GPU suites start. Gates in one group (the names between commas above) run at the
same time and the stage waits for all of them: `tests`, `e2e-qdrant` and `qodana` need nothing of each other (each pytest
process starts a Qdrant node or cluster of its own, named with a random tag and published on random ports, and holds one
embedder and reranker pair on the GPU; Qodana needs Docker and the CPU only), so they overlap, and the push takes as long as
the slowest of them. `coverage` comes after `tests` and `e2e-qdrant`, whose data it reads, and shares its group with
`memray`; `model-matrix` comes next and alone, because it loads one pair of engines at a time and a push that touches no model
leaves it out (see [The model matrix gate](#the-model-matrix-gate)); `mutation` is last, so the one gate that can run for hours
never starts after a failure that a shorter gate would have found. A group's pytest processes together stay inside the GPU memory budget of the preflight
(`registry.GPU_PROCESSES`, checked by a test for the 24 GiB card): a card with less memory than the one in
[GPU models](gpu-models.md) may need `SKIP` for one gate of the group, run on its own.

`malware` and `vex` are in `pre-commit` and report `SKIP` unless a file they read is staged: `uv.lock`, the lock file and
`package.json` of the test harness image, `pyproject.toml` or `.trivyignore` for `malware`, the VEX document or `.trivyignore`
for `vex`. `vex` reads two local files. `malware` asks api.osv.dev, so a commit that stages `uv.lock` while offline fails it,
with the cause; `SKIP=malware` leaves it out once, and the push runs it again.

`wheel` is not in `pre-commit`: it installs the locked dependencies, which needs PyPI and NVIDIA's index, so a commit
made offline must not fail on it. `package`, which is in `pre-commit`, runs `uv build`, which fetches the pinned build
requirements (`hatchling`, `hatch-vcs`) unless the uv cache holds them: a first commit with an empty cache needs PyPI. It runs in `pre-push` and in `ci`, where the network is a given, and fails (never
skips) without it. A commit that stages only a workflow, a hook, `pyproject.toml` or `uv.lock` still meets the
`architecture` gate, which runs when a staged file is one that the architecture tests read (`app/`, `scripts/`,
`tests/architecture/`, `.github/`, `.githooks/`, `test_harness/docker/`, `main.py`, `pyproject.toml`, `uv.lock`,
`architecture.md`, `.python-version`, `flake.nix`, `tests/integration/`: `test_mutation_sandbox.py` reads the integration tests;
`test_licensing_headers.py` reads the notice of every source file and the license texts, so `fuzz/`, `test_harness/`,
`REUSE.toml`, `LICENSE` and `LICENSES/` count too; a staged test of `tests/e2e` or `tests/cluster` does not run the gate, and
the `reuse` gate, which always runs, catches a file without a notice at the commit, so that the form of the notice is first
checked in the push).
`tests-fast` also runs when a staged file is one that the integration tests read besides code (`docs/`, `README.md`,
`CHANGELOG.md`, `.env.example`, `release-superseded.json`, `.github/`), so a docs-only commit meets the reference-document
tests at the commit and not first at the push. For such a commit alone (no Python file and no test staged) it runs only the
test files that read what is staged, not the whole of `tests/integration`: `scripts/quality/test_inputs.py` finds them from the
source of the tests (a string that names the input, a support module or a `conftest.py` that does, or a read of the whole tree),
so a documents-only commit runs a few dozen files and no GPU test to speak of. `tests/integration/test_test_inputs.py` plants each
kind of reader, so a new reader is found without anyone listing it, and fails when an entry of `TEST_INPUTS` has no reader. The
push runs the whole suite, with coverage. A commit that only deletes files is not an empty one: the removed paths count
for the gates over the whole project (mypy, vulture, import-linter, the tests, shellcheck, actionlint), and nothing is linted
in a file that is gone.

`pre-commit` scopes ruff, bandit, semgrep, radon and pylint to the staged files, `shellcheck` and `actionlint` to the
shell scripts and the workflows (they lint every one of them when one is staged: `-x` follows `source` into the others,
and it takes under a second). `reuse` checks every file that git sees on every run (about two seconds): a new file, a changed
`REUSE.toml` or a removed license text can leave any other file without a notice. mypy, vulture,
import-linter and the tests always run over the whole project (a changed signature breaks unchanged
callers) but are skipped when nothing relevant is staged. `QUALITY_FULL=1` makes `pre-commit` check the
whole project. So does staging the configuration of a gate (`pyproject.toml`, `uv.lock`, `ruff.toml`, `radon.cfg`,
`pytest.ini`, `vulture_whitelist.py`, `trivy.yaml`, `.trivyignore`, `.semgrepignore`, `.shellcheckrc`, anything under
`.semgrep/`): a changed rule or pin can fail a file that is not staged, and a scoped gate would report `SKIP`.
Semgrep keeps to its local rules in a scoped `pre-commit` run (the registry packs need the network) and runs the
packs in every other run.

## Where the gates run

Hosted CI runs on GitHub's Ubuntu runners and has no NVIDIA GPU. It runs the gates by
name, split across jobs (`stage ci` runs the same set in one go on a developer machine); the one self-hosted workflow is
described [below](#the-self-hosted-gpu-runner):

| Workflow and job | What runs |
|---|---|
| `quality.yml` job `static` | ruff, imports, bandit, semgrep (with `p/python p/security-audit`, the default of the gate), shellcheck, actionlint, reuse, vulture, radon-cc, radon-mi, code-caps, mypy, pylint |
| `quality.yml` job `trivy` | `vex` and `malware` first (standard library only, on the bare setup-python of the job), then `trivy`, with the pinned release binary downloaded and checked against its SHA-256 (no Docker image). The job is a required status check, so the two gates are part of it and add no check name |
| `ci.yml` job `lint` | the `architecture` gate (`tests/architecture`: the import contracts, the rule proofs and the rules of these workflow files) and the `ruff` gate |
| `ci.yml` job `smoke-test` | the `package` gate and the `wheel` gate, see [The wheel gate](#the-wheel-gate); the checkout is shallow, because both gates build a copy without git history and pin the version themselves |
| `publish.yml` job `verify` | on a dispatch on a `v<version>` tag: checks the signed files of the GitHub release again (digests, cosign identity of `release.yml`, the release guard) and runs `dist-check` on them (a package that holds model weights, engines, native libraries or other files than source is refused), before the job `publish` uploads them to PyPI; see [release.md](release.md) |
| `publish-testpypi.yml` job `verify` | the rehearsal of the same upload on TestPyPI, advisory and not a gate: the checks of the job `verify` of `publish.yml`, step for step (a test builds one from the other with a closed table of differences), before its job `publish` uploads the files to TestPyPI in the environment `testpypi`; started by `scripts/release-testpypi.sh`, see [release.md](release.md) |
| `release.yml` jobs `sign-artefacts` and `provenance-artefacts` | on a `v<version>` tag: rebuilds the package from the committed `release-digests.json`, refuses to sign unless the rebuild is byte-identical, runs `dist-check`, signs each file with cosign (keyless) and attests them (SLSA-3), makes, checks and signs the SBOM of the release, and refuses a tag whose section of `CHANGELOG.md` is missing, repeated, empty or too long before it builds, because that section is the body of the GitHub release; started by `scripts/release-pypi.sh`, see [release.md](release.md) |
| `scorecard.yml` job `analysis` | on a push to `main` and on a manual run: OpenSSF Scorecard of the repository, published to scorecard.dev and to code scanning; not a gate, and it checks no code of ours, see [OpenSSF Scorecard and Dependabot](#openssf-scorecard-and-dependabot) |
| `codeql.yml` job `analyze` | on a push to `main` and on a pull request into `main`: CodeQL analysis of the Python code and of the workflow files (one run for each language, no build), the alerts sent to code scanning; not a gate, it has no local equivalent and needs nothing local, see [OpenSSF Scorecard and Dependabot](#openssf-scorecard-and-dependabot) |

A workflow step calls a gate by its name (`uv run --frozen python -m scripts.quality gate <name>`) and holds no check
of its own: a command that guards the project is a gate first. `tests/architecture/test_workflows.py` fails when a gate
of the `ci` stage is missing from the workflows. The only other commands in `ci.yml` and `quality.yml` install a tool
(`setup-uv`, `uv sync`, the pinned trivy binary); the checks of `release.yml`, `publish.yml` and `publish-testpypi.yml` (tag shape, digests,
cosign identity, the release guard) need a release and its signed files, so they are not hook gates, and `actionlint`
and `shellcheck` lint those workflows too.

Every `uv sync` of these workflows uses `--locked` and leaves out `tensorrt-cu13-libs` (`--no-install-package tensorrt-cu13-libs`), the
3.8 GB of TensorRT libraries that no hosted check loads; `tensorrt-cu13`, `tensorrt-cu13-bindings` and `cuda-python`
(small) are installed, and mypy and pylint pass with them. These jobs were run in a clean container with no GPU and no
Docker, from the workflow steps themselves.

`tests/architecture/test_workflows.py` fails when a workflow breaks the rules: every job (except those of `gpu-ci.yml`, the one
self-hosted workflow) on a hosted `ubuntu-*` runner, no container or service, no schedule, no `pull_request_target`; in `ci.yml`, `quality.yml`, `scorecard.yml` and
`codeql.yml` (the workflows that run on a push to a branch or on a pull request) no secret, a
read-only token at the top and `persist-credentials: false` on every checkout; in `ci.yml` and `quality.yml` only the gates above by name (never `tests`, `e2e-qdrant`,
`coverage`, `memray`, `qodana`, `mutation`), the environment installed without the TensorRT libraries, a concurrency
group of `${{ github.workflow }}-${{ github.ref }}` that cancels the older run of the same ref (in all four), and the trivy version in
`quality.yml` equal to `TRIVY_VERSION` in `scripts/quality/security.py`. Separate tests fix the shape of
`scorecard.yml` (three) and of `codeql.yml` (one), see [OpenSSF Scorecard and Dependabot](#openssf-scorecard-and-dependabot). Because a job runs on an ephemeral hosted
runner with a read-only token and no secret, a pull request from a fork needs no special handling. Set the repository to
require approval for all outside contributors (Settings, Actions, General): that setting is not in the repository.

Hosted CI does not run the tests, so a green hosted CI proves the static gates only. The tests are proven by the pre-push hook of
the machine that pushed, and a push made with `git push --no-verify` or with `SKIP=` skipped that proof, and by the self-hosted
runner below once it is installed.

### The self-hosted GPU runner

`gpu-ci.yml` runs on one self-hosted runner, on the owner's GPU machine, which has the GPU that hosted runners do not. It runs `tests`, `coverage` and `memray` in the job `gpu gates (tests, coverage, memory)` and
`mutation` (on the functions of `app/` that the change touches) in `gpu mutation (changed modules)`, each by its gate name, after a preflight
that waits for free GPU memory, with a throwaway Qdrant node that the job starts on loopback. Its checks are required on `staging` and `main` and informational
on `dev`, so that a promotion pull request cannot merge before the full pass. The node-control cluster tests and Qodana stay in the
manual `stage promotion` and in `pre-push` (they need Docker).

The runner runs code on the owner's machine, so the workflow is the narrowest one in the repository:
`tests/architecture/test_gpu_ci_workflow.py` holds the labels, the events (a push to `dev`, `staging` and `main`; a pull request
whose head is a branch of this repository; a Dependabot one only with the label `run-gpu`), the guard in the `if` of every job, the
read-only token with no secret, the pinned actions, the concurrency group (per ref, never cancelling), the absence of Docker, a
schedule, `pull_request_target` and `workflow_run`, and the gates it may call (`tests`, `coverage`, `memray`, `mutation`, never
the hosted ones). The runner is a locked-down user in a network namespace that reaches GitHub, the package indexes and the resolver
(and the Qdrant address, which the jobs do not use) and nothing else of the LAN or of the PC. How it is installed, what it can reach, how it is proved, the required checks and
the runbook are in [docs/ci-runner.md](ci-runner.md).

### Changes of Markdown files alone

When every changed file ends in `.md` (`scripts/quality/changes.py`), the gates that a document cannot fail are left out:

- `pre-push` runs `reuse`, `trivy` (secret scan), `architecture`, `package` (README.md is the long description) and
  `tests`, which then runs only the test files that read a document, without coverage. `code-caps` is left out: it reads
  Python files only.
- Hosted CI runs the architecture tests, `reuse`, `trivy` and `package`; CodeQL analyses nothing.
- GPU CI runs `tests` narrowed the same way; coverage, memory budgets and mutation are left out.

In a workflow the steps are skipped, never the jobs, so every required check still reports. A pull request is compared
with its base, a push to `dev`, `staging` or `main` with the commit the branch held before, any other push with `dev`.
Anything unclear means a full run. `QUALITY_FULL=1 git push` or `ONLY=<gate>` runs the gates anyway.

### The pre-push hook is the GPU gate

`git push` runs `.githooks/pre-push`, which runs `uv run --frozen python -m scripts.quality stage pre-push`. The push
is refused (the hook exits non-zero, git sends nothing) when:

* any gate of the pipeline fails, and the gates after it do not run;
* the machine has no usable NVIDIA GPU, or no Docker daemon that can start Qdrant: `tests`, `e2e-qdrant`, `memray` and
  `model-matrix` run suites whose `conftest.py` ends the pytest run with exit code 2 and the cause, and `e2e-qdrant` and
  `model-matrix` check the daemon themselves; none of them skips;
* trivy, Qodana or semgrep cannot run because their tool is missing;
* `uv` is missing;
* the pushed commit is not the checked-out `HEAD`: the gates check the working tree, so they cannot vouch for another
  commit. Check the branch out and push it from there. Annotated tags are looked through to their commit.

The gates read the working tree, not the commit, so commit your changes first: an uncommitted edit to a tracked file
is tested as if it were pushed. `tests/integration/test_pre_push_hook.py` runs real `git push` commands against a
bare repository with a stand-in `uv` (a passing and a failing pipeline, no `uv`, another branch, a tag, a deletion);
`tests/integration/test_pre_push_pipeline.py` proves the order, that each gate failing refuses the push, and that a
missing tool fails its gate; `test_gpu_preflight.py` and `test_qdrant_preflight.py` run the real suites without a GPU
and without Docker and check that each ends the run.

## OpenSSF Scorecard and Dependabot

`.github/workflows/scorecard.yml` runs [OpenSSF Scorecard](https://github.com/ossf/scorecard) on the repository and
publishes the result to scorecard.dev, which the Scorecard badge of the README reads. The result is at
<https://scorecard.dev/viewer/?uri=github.com/Axiumine/aximem>; it does not exist, and the badge shows an error, until
the first run on `main` has published one. The workflow is not a gate: Scorecard rates the settings and the history of
the repository, not our code, so it has no entry in `scripts/quality/registry.py` and no hook runs Scorecard (the `actionlint` gate and the
architecture tests do check the file, like any other workflow).

* **Triggers.** A push to `main` and `workflow_dispatch`. Scorecard reads the default branch only, so the job skips any
  other ref and any fork. There is no schedule, because the repository forbids one in a workflow
  (`test_no_workflow_is_scheduled`): a push to `main` refreshes the result, and a manual run
  (`gh workflow run scorecard.yml`, or Run workflow in the Actions tab) refreshes it after a change that fires no push
  event, such as a change of the repository rules. The action's README supports `push` and `schedule` and marks
  `workflow_dispatch` (and `pull_request`) as experimental, so the push to `main` is the trigger to rely on and the manual
  run is a convenience.
* **The token.** The run uses the default `GITHUB_TOKEN`, with no personal access token and no secret. The action reads
  repository rules (rulesets) with it, but not classic branch protection, which needs an admin token, so
  Branch-Protection is scored from the rulesets only and some details of that check, and of others that need more than
  read access, stay partial.
* **What the job does.** It checks the code out without keeping the token, runs `ossf/scorecard-action` with
  `publish_results: true`, keeps the SARIF file as a build artifact for five days and uploads it to code scanning. The
  token is read-only at the top of the file; the one job adds `id-token: write` (the action signs the result with it, and
  scorecard.dev verifies the signature) and `security-events: write` (the upload to code scanning). There is no secret and
  no personal access token.
* **Docker.** `ossf/scorecard-action` is a Docker container action, which the hosted runner starts by itself. The
  workflow has no Docker step of its own and needs no daemon of ours, so it does not go against the rule that no workflow
  uses Docker (`test_no_step_needs_a_gpu_or_docker` reads the steps, and the name, `uses` and `run` of none of them names Docker).
* **What scorecard.dev accepts.** The API refuses to publish the result of a workflow that breaks the restrictions listed
  in the [action's README](https://github.com/ossf/scorecard-action#workflow-restrictions): no `env` or `defaults` at the
  top or in the job, no write permission at the top, `id-token: write` in the Scorecard job only, an Ubuntu runner, and
  steps that are only `uses` of `actions/checkout`, `actions/upload-artifact`,
  `github/codeql-action/upload-sarif` and `ossf/scorecard-action`. The workflow would still run if it broke one, and the
  badge would not change, so the three `test_the_scorecard_*` tests of `tests/architecture/test_workflows.py` (the workflow,
  its job, its steps) fail first. Every action is pinned to a commit like those of the other workflows.
* **The release guard sees it.** `scripts.release.ci_green` reads every push-triggered run of `main` on the release
  commit, so a Scorecard run that fails (the API refused the result, or Scorecard was unreachable) stops the release
  until the run is repeated with `gh run rerun`. A run that the `if` of the job skipped counts as skipped, not as failed.
  The same holds for a failed (or cancelled) CodeQL run: re-run the workflow, and do not edit the guard.

`.github/workflows/codeql.yml` runs [CodeQL](https://codeql.github.com/) with the advanced setup (a workflow file, not the
default setup of the repository settings), which is also what the Scorecard check SAST looks for: a call of
`github/codeql-action/analyze` in a workflow. It is not a gate either, and it needs nothing local: no tool in the `dev`
group, no hook and no entry in `scripts/quality/registry.py`.

* **Triggers and languages.** A push to `main` and a pull request into `main`; no schedule and no `pull_request_target`.
  The job `analyze` runs once for each language of its matrix: `python` and `actions` (the workflow files). The CodeQL
  Python extractor lists Python 3.14, the version of `.python-version`, as supported. Both languages use
  `build-mode: none`, so there is nothing to install or build, and the results of each language go to code scanning
  under the category `/language:<language>`.
* **The token.** Read-only at the top of the file; the one job adds `security-events: write` for the upload of the
  alerts. The repository is public, so the job needs no `actions: read`. The checkout does not keep the token, there is no
  secret, and every action is pinned to a commit.
* **Hosted runner, no Docker.** An Ubuntu runner, no container or service, no step of ours that starts Docker.

`.github/dependabot.yml` configures Dependabot version updates for the `github-actions` ecosystem, for `uv`
(`pyproject.toml` and `uv.lock`) and, for the image of the UAT walkthrough harness in `test_harness/docker`, for `docker`
(the digest-pinned `node` base image of its Dockerfile) and `npm` (`package.json` and `package-lock.json`), weekly, with at
most three open pull requests for each, the minor and patch updates of an ecosystem in one pull request and the commit
prefix `chore(deps)`. It is a setting of GitHub's Dependabot service, read
from the default branch: it is not a workflow, adds no trigger to `.github/workflows` and runs nothing on a runner of
ours. Its pull requests run `ci.yml`, `quality.yml` and `codeql.yml` like any other. Four things are left out of it on
purpose, and the file says why: the `slsa-framework/slsa-github-generator` reference of `release.yml`, which is changed
together with `SLSA_GENERATOR_VERSION` and `SLSA_GENERATOR_COMMIT`, the three TensorRT packages, which are bumped by hand
as [GPU models](gpu-models.md) describes, a new major version of the `node` image, which is chosen by hand, and a new major
version of `google-genai`, which waits until the adapter and its tests are changed for version 3 (hosted CI runs no provider
test, so a pull request for it would be green whatever it breaks). `.github/CODEOWNERS` names the lead maintainer ([MAINTAINERS.md](../MAINTAINERS.md))
as the owner of every file.

`.bestpractices.json` at the repository root prefills the [OpenSSF Best Practices](https://www.bestpractices.dev/) badge form.
When the badge entry of the project is first edited for a section of the form, and again each time the maintainer clicks
"Save (and continue)" with the robot icon, the badge application reads the repository and takes the `<criterion>_status` and
`<criterion>_justification` pairs of the file as proposed answers (the file format is described in the badge project's
`docs/bestpractices-json.md`). They are proposals: the maintainer reviews every answer in the form and saves it, and a
criterion that is not in the file is simply unanswered. The file holds only what the repository itself shows, each answer with a
justification that names a file of the repository, so it stays true only while those files do. Two answers also rest on a
GitHub setting that is enabled for the repository: `vulnerability_report_private` (private vulnerability reporting) and
`no_leaked_credentials` (secret scanning and push protection); the maintainer confirms them in the form. The file leaves out
the answers that depend on a person (knowing secure design and common errors, code review standards, two-person review, the
number of maintainers, two-factor authentication), on the state of the project at a moment (response times to reports and
issues, the age of known vulnerabilities) and most gold-level criteria; of the gold level it answers `copyright_per_file`
and `license_per_file`, which the headers show (see [Licensing headers](#licensing-headers)). When a document that a
justification points to is renamed or removed, update the file in the same commit. It is not a gate and not part of the
wheel or the sdist.

## Gates

| Gate | What it enforces | Config |
|---|---|---|
| `ruff` | lint: 54 rule groups on (pyflakes, pycodestyle `E` `W` with `E501` at 140 columns, pep8-naming, bugbear, pylint `PLC` `PLE` `PLW` `PLR`, security `S`, simplify, pathlib, returns, tryceratops, mccabe, flynt, ...); off inside them: `TRY003`, `PT011`, `G004`, `PLC0415`, and `PLR2004` in `tests/`, each with its reason in the file; not selected: `ANN`, `D`, `EM`, `FBT`, `TC`, `T20`, `INP` and the preview rules `CPY` and `DOC`, see [Warnings](#warnings) | `ruff.toml` |
| `imports` | layer contracts routes → services → protocols → repositories | `[tool.importlinter]` |
| `bandit` | security lint on app/main/harness/scripts/fuzz | `[tool.bandit]` |
| `semgrep` | repo-specific rules (no `print` on the MCP stdout path, deprecated asyncio, Qdrant writes outside `store.py` or without `wait`, …) and the registry packs `p/python p/security-audit` (`SEMGREP_PACKS` in `scripts/quality/static.py`; they need the network, so a scoped `pre-commit` run keeps to the local rules; `SEMGREP_PACKS` in the environment replaces them, empty leaves them out). Uses `semgrep` on `PATH`, else `uvx`, else the pinned Docker image; fails when none can run | `.semgrep/aximem.yml`, `.semgrepignore` |
| `shellcheck` | `shellcheck -x` with `SHELLCHECK_OPTS` emptied (`shellcheck-py`, pinned in the `dev` group) over every shell script the project holds: the files named `*.sh` and the files whose first line names `sh`, `bash`, `dash` or `ksh`, tracked or untracked and not ignored (the files of `.githooks/`, `scripts/*.sh`, `scripts/lib/*.sh`, the fake tools of `tests/release_support/fake_bin/`); fails when the binary is missing from the environment, or when the interpreter is not in a virtual environment (a system `bin/` would hold unpinned tools) | `.shellcheckrc` (it holds no option; its presence stops the search for a user-level rc file) |
| `actionlint` | `actionlint` (`actionlint-py`, pinned in the `dev` group) over `.github/workflows/*.yml`: expressions, contexts, the job and step schema, and the `run:` blocks through the same pinned shellcheck (the gate puts the `bin/` of the environment first on `PATH` and passes `-shellcheck`, because actionlint lints `run:` blocks only with a shellcheck it finds); fails when a binary is missing. `actionlint-py` is an sdist in `uv.lock`: the first `uv sync` builds it and it downloads the pinned `actionlint` binary from github.com (checked against the SHA-256 in the sdist), so a sync needs GitHub as well as PyPI | `.github/actionlint.yaml` (optional) |
| `reuse` | `reuse lint-file` (the FSFE `reuse` tool, `reuse[charset-normalizer]` pinned in the `dev` group) over every file that git sees, tracked or untracked and not ignored, 200 files per call: each has a copyright notice and a license identifier, in the file or in `REUSE.toml`, and `LICENSES/` holds the text of every license named. Always the whole project. The gate fixes the environment of the tool (`REUSE_ENCODING_MODULE=charset_normalizer`, messages in English), so the result does not depend on libmagic or on the language of the machine; it needs no network, and fails when the binary is missing from the environment, or when the interpreter is not in a virtual environment. See [Licensing headers](#licensing-headers) | `REUSE.toml`, `LICENSES/` |
| `vulture` | dead code, min confidence 60 | `[tool.vulture]`, `vulture_whitelist.py` |
| `radon-cc` | no function/method rated C or worse (minimum rating B), tests included | `radon.cfg` |
| `radon-mi` | every file maintainability grade A (score above 19), tests included | `radon.cfg` |
| `code-caps` | AST size caps over every tracked `*.py` file of the repository, tests included: a file at most 500 lines, a function or method 50, a class 300, 4 parameters, 4 levels of nested blocks; held to a baseline that only goes down, see [The code-caps gate](#the-code-caps-gate) | `scripts/check_code_caps.py`, `.code-caps-baseline.json` |
| `mypy` | type check of `app`, `main.py`, `scripts`, `fuzz` in `strict` mode (every function annotated, no bare generic, no implicit re-export, no stale `type: ignore`), plus `warn_unreachable`, `disallow_any_unimported` and nine optional error codes that the code already satisfies (`redundant-expr`, `truthy-bool` and `explicit-override` are left off, see [Warnings](#warnings)) | `[tool.mypy]` |
| `pylint` | score at least 8/10 (the score is 8.00; most of the findings are `line-too-long` at 100 columns, a limit that ruff does not enforce: it stops at 140; `pre-commit` runs pylint on the staged files without the convention and refactor checks, `--disable=C,R`, so the 100 columns are counted only by the project-wide run in `pre-push` and `ci`), with the extensions that the code base satisfies completely | `[tool.pylint]` |
| `architecture` | `tests/architecture`: the import contracts and the proofs of their rules, the rules of the workflow files, the shape of the release workflows; no GPU and no Docker | `[tool.importlinter]`, `tests/architecture/` |
| `package` | the wheel and the sdist built from this checkout hold source only, see [Package contents](#package-contents) | `scripts/quality/package.py`, `[tool.hatch.build.targets.*]` |
| `wheel` | the built wheel installs on the locked dependencies, starts and resolves, see [The wheel gate](#the-wheel-gate) | `scripts/quality/wheel.py` |
| `sbom` | the SBOM that `release.yml` signs can be made from `uv.lock` and is valid: `scripts/release/sbom.py` makes it with the `uv` of the machine (`uv export --frozen --format cyclonedx1.5`, offline) and checks CycloneDX 1.5, one component with a name, a version and a purl for each package the lock reaches from the wheel's dependencies and none for the `dev` group, the root component Aximem with the version, and a graph whose every reference exists; two runs must give the same bytes. The version is the static one of `pyproject.toml`, else the rehearsal version `0.0.0`. Fails (never skips) without `uv`. In `pre-push` only: it needs no GPU and no Docker, but guards the release, which no push reaches, so it is not in the `ci` stage that hosted CI runs by name. See [Releasing Aximem](release.md#the-sbom) | `scripts/quality/sbom.py`, `scripts/release/sbom.py` |
| `snapshots` | syrupy snapshot tests (`-m snapshot`): CLI argument tree, settings defaults, Qdrant collection layout and payload types, MCP meta-tool signatures and tool catalogue, HTTP route table | `tests/integration/test_snapshots.py`, `tests/e2e/test_snapshots_e2e.py` |
| `tests-fast` | `tests/integration` in [two pytest processes at the same time](#two-pytest-processes), stopping at the first failure (the architecture tests are the `architecture` gate); every warning is an error (`filterwarnings = error`, see [Warnings](#warnings)) | `pytest.ini`, `tests/hardware_markers.py` |
| `tests` | architecture + integration + end-to-end on one Qdrant node, in [two pytest processes](#two-pytest-processes), with branch coverage written to `.coverage-data/tests/.coverage` and `.coverage-data/tests-light/.coverage` (erases those files' earlier data first); every warning is an error, as in `tests-fast` | `[tool.coverage.*]`, `pytest.ini` |
| `e2e-qdrant` | `tests/cluster` (`-m cluster`) against a real three-node Qdrant cluster (replication factor 3, write consistency 2, strong ordering, API key and internal authentication; the restore tests also start a four-node and a second three-node cluster), with its coverage written to `.coverage-data/e2e-qdrant/.coverage` (fails without a GPU or without Docker) | `tests/cluster/conftest.py`, `tests/qdrant_support.py` |
| `coverage` | combined **100 %** line and branch coverage of `app` and `main.py`, from the single-node and cluster runs together (`coverage combine --keep` of the two data files written since the stage began, then `coverage report --fail-under=100`) | `[tool.coverage.report]` |
| `memray` | memory budgets (`@pytest.mark.limit_memory`) via pytest-memray, run as `pytest tests/e2e -m memory --memray` (Linux/macOS only) | `tests/e2e/test_memory_budget_e2e.py` |
| `model-matrix` | `tests/models` against `tests/fixtures/models`: the engine of every embedder and reranker of `SUPPORTED_MODELS` on the real GPU, held to its CPU fp32 reference, and each embedder and reranker pair from a save to a reranked search on a real Qdrant node; in a push, only when the push touches `MATRIX_INPUTS`; see [The model matrix gate](#the-model-matrix-gate) | `tests/models/support.py`, `scripts/quality/model_matrix.py` |
| `trivy` | HIGH/CRITICAL vulnerabilities (fixed ones), secrets and misconfigurations (`fs` scan); the binary named by `TRIVY_BIN` or on `PATH`, else the pinned Docker image; fails when neither is available; it skips `mutants/` (mutmut's untracked copy of the project, whose own `uv.lock` holds the old pins until the next mutation run) like `.venv` and `test_harness/runs`; what is done with a finding, and with the ones it does not report, is in [Dependency findings](#dependency-findings) | `trivy.yaml`, `.trivyignore` |
| `malware` | no locked dependency is a malicious package: `uv.lock` (read with `tomllib`) and the `package-lock.json` of the test harness image are read, and OSV (`POST https://api.osv.dev/v1/querybatch`, ecosystem `PyPI` and `npm`) is asked about every package at its locked version; an id that starts with `MAL-` fails the gate. An unreachable API, a malformed answer and a package from a git, path or URL source (it cannot be asked about) fail it too; nothing passes by not looking. Standard library only. Accepted findings are the entries of `.trivyignore`. See [Malicious dependencies](#malicious-dependencies) | `scripts/quality/malware.py`, `.trivyignore` |
| `vex` | `security/aximem.openvex.json` is an OpenVEX v0.2.0 document in the shape the specification gives, and every entry of `.trivyignore` still in force has a `not_affected` statement with a justification and an impact statement. Standard library only; reads two local files. See [Vulnerabilities that do not affect Aximem](#vulnerabilities-that-do-not-affect-aximem-vex) | `scripts/quality/vex.py`, `security/aximem.openvex.json`, `.trivyignore` |
| `qodana` | Qodana Ultimate Plus (`jetbrains/qodana-python`), token from Infisical when this machine has the `INFISICAL_*` connection, else from `QODANA_TOKEN` in the environment or the `.env` (see [Secrets](#secrets)); analyses a `git archive` export of `HEAD` (uncommitted changes are not seen) with `--image`; its `bootstrap` installs the locked environment without `actionlint-py` (an sdist that downloads its binary from GitHub when built; no module imports it, trivy scans it in `uv.lock`), so the bootstrap does not need GitHub; fails when the `qodana` CLI or the token is missing | `qodana.yaml` |
| `mutation` | mutmut on the functions of `app/` that the push changes, not on whole modules (`MUTATION_SCOPE=modules` restores them; see Mutation testing: an old survivor in a function that the push leaves alone no longer fails it) (a mutant whose worker failed outside the tests, "suspicious", is run once more alone, and checked with pytest itself when it breaks the collection of the tests, before the verdict); survivors above `MUTATION_MAX_SURVIVORS` fail, and so does any targeted mutant that was never tested (whatever the tolerance) and a results listing that cannot be read or holds no mutant; the run gets a data directory of its own (a mirror of the model cache), so no mutant writes in `~/.local/share/aximem`; one run may take 24 h (`MUTATION_TIMEOUT_S`). Runs in every `pre-push`, see below | `[tool.mutmut]` |

`radon cc . -a -nc` and `radon mi . -s` work from the repository root and report the same files the
gates check (`radon.cfg` excludes virtualenvs and generated paths).

### The code-caps gate

`scripts/check_code_caps.py` (standard library only) holds every Python file of the repository to five size caps, so that the
files, functions and classes of the project stop growing while the existing ones are brought down at the pace of the changes
that touch them. It reads the files that `git ls-files '*.py'` lists, so `app/`, `scripts/`, `tests/`, `test_harness/`,
`fuzz/`, `main.py` and every other tracked Python file count, tests included. The generated `app/_version.py` (made by
hatch-vcs, git-ignored) is skipped by name should it ever be tracked; a file that git does not track is not read until it is added.

| Cap | Limit | What is counted |
|---|---|---|
| `file` | 500 lines | the lines of the file |
| `function` | 50 lines | `end_lineno - lineno + 1` of a `def` or `async def`, from the `def` line (decorators are not counted) to its last line; a method and a nested function are each measured on their own, so an outer function still holds the lines of the inner one |
| `class` | 300 lines | the same measure for a `class`, methods included |
| `params` | 4 | every parameter of one function: positional-only, positional, `*args`, keyword-only and `**kwargs`; a first parameter named `self` or `cls` is not counted |
| `nesting` | 4 | the deepest chain of blocks (`if`, `for`, `while`, `try`, `with`, `match` and the `async` forms) in one function. The statements of the function body are at depth 0, so the first `if` is depth 1. An `elif` stays on the level of its `if`; an `if` under `else:` is one level deeper. A `try` counts once, whichever of its branches holds the deeper block. A nested `def` or `class` starts a count of its own and adds nothing to the outer function |

A violation is keyed by the path, the cap and the qualified name (`app/a.py::function::Class.method`, a nested function is
`outer.inner`, the file itself is `<module>`), and `.code-caps-baseline.json` at the repository root stores the measured value
of each one that existed when the gate was added: a JSON object sorted by key, two-space indent, a final newline. Two
definitions with one name (a property and its setter) are one key, with the larger value. The gate **fails** for

- a violation that is not in the baseline: new code that goes over a cap, and code that moved (a renamed file or function is a
  new key; a rename that keeps the numbers is a reason for `--update-baseline --allow-growth`, named in the commit);
- a violation whose value is larger than the baseline holds: a function that grew from 60 to 61 lines.

A violation that shrank, or is gone, passes, and the run prints `baseline can be tightened: run --update-baseline`. Each offence is
one line, `path:line: kind name value > cap (baseline N)` (`baseline none` for a new one), in the order of path and line, then a
summary line; the exit code is 0 or 1. The summary of a passing run is shown only by the script itself: the stage prints
the output of a gate that failed, so run the script by hand to see the hint.

```bash
uv run python -m scripts.quality gate code-caps                     # what the hooks and CI run
python3 scripts/check_code_caps.py                                 # the same, with the hint on a pass
python3 scripts/check_code_caps.py --update-baseline               # after fixing: lower the baseline
python3 scripts/check_code_caps.py --update-baseline --allow-growth   # only to create it, or for a justified move
```

**The baseline only goes down.** `--update-baseline` rewrites the file from the current tree and refuses, with the offences
listed and the file left as it was, to add an entry or raise a value unless `--allow-growth` is given as well. So the normal
way to pass the gate is to fix the code (split the function, take a parameter object, flatten the nesting), then run
`--update-baseline` to lock in the lower number and commit the file in the same change. `--allow-growth` exists to create the
first baseline and for a move that cannot keep its numbers (a file renamed, a function split in two whose halves are both
still over a cap); a commit that uses it says why. Never edit the numbers of the file by hand and never raise a cap to make a
change pass. The gate always measures the whole repository (it takes about a second), whichever files are staged; a change of
Markdown files alone leaves it out (`DOCS_GATES`), and `ONLY=code-caps` or `QUALITY_FULL=1` runs it anyway.

It runs in `pre-commit`, `pre-push`, `ci` and the job `static` of `quality.yml`. `tests/integration/test_quality_code_caps.py` writes
files into scratch repositories and proves each cap, `self` and `cls`, async and nested definitions, the ratchet and the refusal of
`--update-baseline`. The script sits outside the coverage report (`[tool.coverage.run] source` is `app` and `main`) and outside
mutation testing (`source_paths` is `app/`); its tests cover every line and branch of it.

### Warnings

Aximem turns on the warnings of its tools wherever that is practical, so that an error is found while the code is written (the
OpenSSF Best Practices criterion `warnings_strict`). Each setting lives in the config file of its tool, and what is left
off is listed there with the reason and the count of findings it would raise, so a reader sees what was not enabled and why.
No rule or threshold that was on before was loosened: the findings were fixed in the code, or one line carries an exception.

* **`ruff`** (`ruff.toml`, target `py314`): 54 groups are on, among them `E` and `W` (pycodestyle), `N` (pep8-naming), `B`
  (bugbear), `BLE`, `ASYNC`, `DTZ`, `S`, `TRY`, `PTH`, `RET`, `SIM`, `RUF` (which also reports a `# noqa` that no longer
  suppresses anything), `ERA` (commented-out code), `FLY` (flynt), `C90` (mccabe) and the `PL` groups with the size limits of
  `[tool.pylint.design]`. Every ruff group (`uv run ruff linter`) is on, or listed at the end of `select` with the count of
  its findings, or a single rule of it is in `ignore` with its reason. Ruff enforces 140 columns (`E501`, set in
  `[lint.pycodestyle]`) and pylint 100 under `fail-under` 8.0 (see below), so a line of 101 to 140 columns costs pylint score
  and fails no gate; `pre-commit` runs pylint on the staged files without the convention checks (`--disable=C,R`), so the 100
  columns are counted only by the project-wide run in the `pre-push` and `ci` stages. Four lines over 140 columns carry a
  `# noqa: E501 - reason` (two tool descriptions and an expected CLI help text, which tests pin, and one embedded script). Off
  inside the groups, each with its reason in the file: `TRY003` (356), `PT011` (87, all in tests), `G004` (28; the log
  masking filter treats a message and its arguments apart) and `PLC0415` (207; the lazy imports are deliberate).
  `PLR2004` is on in the code (16 findings outside `tests/` were fixed with a named constant) and off in `tests/` (939
  findings: assertions compare with literal expected values). Not selected, with the findings in all code / in `app`: `ANN`
  about 15900 / 90, `D` about 5900 / 317, `EM` 384 / 198, `FBT` 120 / 41, `TC` about 230 / 136 (pydantic, FastAPI and the MCP
  tools need those types at run time), `T20` 185 / 32 (the output of the CLI and the scripts is `print`), `INP` 393 / 0 (the
  test directories are not packages) and two preview rules, `CPY` (about 550 / 98 with `--preview`; the `reuse` gate checks
  the header of every file) and `DOC` (pydoclint, about 1200 / 408 with `--preview`; the docstring policy is not enforced).
  Fixing `ANN`, `EM`, `FBT` or `TC` would change signatures or what a user sees, so they stay off. In `tests/` `ARG` and
  `SLF001` are off too (fixtures requested for their effect, tests that reach into internals on purpose). Recount with
  `uv run ruff check --no-cache --extend-select <GROUP> --statistics`.
* **`mypy`** (`[tool.mypy]`): `strict = true`, `warn_unreachable`, `warn_unused_ignores`, `disallow_any_unimported` and nine
  optional error codes. Measured and left off: `redundant-expr` (3 findings) and `truthy-bool` (2), which flag defensive
  checks on a value that the types say is always true, and `explicit-override` (18), which asks for `@override` on every
  override. `test_harness` is not type-checked (33 strict errors, some of them real, and fixing them would change what the
  harness does).
* **`pylint`** (`[tool.pylint]`): at least 8/10 (`--fail-under=8.0` is in `pyproject.toml` and, as a constant, in
  `scripts/quality/static.py`; raise both together), lines of at most 100 characters (ruff stops at 140, so pylint is the
  stricter of the two, and only through the score), eleven extensions that cost nothing. `pre-commit` runs pylint on the
  staged files without the convention and refactor checks (`--disable=C,R`: a score over a few files means nothing for them),
  so the 100 columns are counted only by the project-wide run in the `pre-push` stage and in the `ci` stage that hosted CI
  runs. The score is 8.00 and 1785 of its findings are `line-too-long`, so a higher threshold needs about 480 lines rewrapped;
  the line length is not raised to get there.
* **`pytest`** (`pytest.ini`): `filterwarnings = error`, so a deprecated call, an unawaited coroutine or a leaked resource
  fails the test that causes it. No `ignore` line follows: the one for the `DeprecationWarning` that `google.genai.types`
  (google-genai 1.66.0) raised at import for `typing._UnionGenericAlias` went with the bump to 2.34.0, which no longer
  imports it on Python 3.14. Two tests carry a
  `@pytest.mark.filterwarnings` for the `RuntimeWarning` that `runpy` raises when a test runs `scripts.release.integrity` or
  `scripts.release.guard` as a program. The dev group pins `httpx2` because `starlette.testclient` warns that `httpx` is
  deprecated for it.
* **Other tools**: `bandit` reports every severity and confidence, `shellcheck` runs at its default severity with no option
  and `actionlint` checks every workflow; `radon` (rank B at most, grade A) and `vulture` (confidence 60) are at their
  floors.

A suppression is as narrow as it can be and carries its reason on the same line (see
[Maintaining the thresholds](#maintaining-the-thresholds)): one rule on one line, a per-file ignore for one rule on one
file, a `type: ignore[<code>]`, or a warning filter that names the message, the category and the module. Recount the
findings of a group that is off with `uv run ruff check --no-cache --extend-select <GROUP> --statistics`.

### Two pytest processes

`tests-fast` and `tests` run their suites as two pytest processes at the same time, which together select every test once.
A test that asks for one of the session fixtures that build the TensorRT engines (`tensorrt_embedder`, `tensorrt_reranker`,
`xlmr_reranker`), or for one that starts or uses a Qdrant node (`qdrant_server`, `qdrant_env`, `isolated_qdrant`,
`qdrant_stack`, `isolated_stack`, `raw_qdrant`), directly or through another fixture, is marked `gpu` or `qdrant` when pytest
collects it (`tests/hardware_markers.py`; a test that starts the models or Docker without a fixture carries
`@pytest.mark.gpu` or `@pytest.mark.qdrant` itself). Then:

* `-m "(gpu or qdrant) and not cluster"` runs in one process on the real GPU and Qdrant node, one test after the other, as
  the whole suite did before. The suite's preflight (`require_gpu`, `require_docker`) ends this run with exit code 2 and the
  cause when the GPU or Docker is unusable, as before; a run that selects no test of these kinds is not stopped for a GPU it
  does not use.
* `-m "not gpu and not qdrant and not cluster"` runs on `pytest-xdist` workers (`-n` the number of cores up to 8,
  `--dist worksteal`), in a process that cannot see the GPU or Docker (`CUDA_VISIBLE_DEVICES=-1`, `DOCKER_HOST` set to a
  socket that is not there). These are the release and script tests that wait on bash, git and a fake `gh`, the settings,
  document and gate tests: about four in five of `tests/integration`. A test that is not marked and takes the GPU or Docker
  anyway fails in this process, instead of loading a fourth engine pair beside the first.

Each process writes its own coverage data file (see [Coverage](#coverage)). The tests that wait on a clock or a poll start
their own temporary directories and ports (`tmp_path`, port 0), so they run side by side; a new test that cannot (a fixed
port, a path outside `tmp_path`) belongs in the serial process: mark it `qdrant` or `gpu` if it truly needs one, or ask in the
pull request for a marker of its own. `pytest -n N` run by hand on the whole suite is still bounded by the GPU preflight
(about 4.5 GiB per worker that holds engines).

### The GPU lock

A gate group that loads the TensorRT models (`snapshots`, `tests-fast`, `tests`, `e2e-qdrant`, `memray`, `model-matrix`, `mutation`: the keys of
`GPU_PROCESSES`) takes a machine-wide lock first, and a second one waits for it, whichever worktree, session or runner job it
comes from. The test preflight waits for free GPU memory, but two processes that start at the same moment both find it free and
both load their engines: the second runs out of memory (`TensorRTStartupError ... OutOfMemory`) and a gate fails for a reason that
is not in the code, as did the local `pre-commit` that started while the runner's push run was loading its models.

* The lock is an `flock` on `/dev/shm/aximem-gpu.lock` (`AXIMEM_GPU_LOCK` names another file) that every local user can open, so it
  is released when the process that holds it ends, however it ends. The file holds the pid, the time and the gate group of the
  holder, and a waiting gate prints them ("waiting for the GPU lock (held by pid 4242 10:00:00 pre-push tests)") and again every ten minutes.
* A group of static gates, `coverage` and `qodana` takes no lock. A command that a gate starts does not ask for it again
  (`AXIMEM_GPU_LOCK_HELD`), and `tests/__init__.py` sets that variable so a test that runs a group with a fake gate never waits for a real one.
* A lock that cannot be opened (a read-only directory, a service that hides `/dev/shm`) is reported and the gate runs without it:
  the lock keeps gates from colliding, and a refused gate would be worse than the collision.
* One gate group holds the lock for as long as it runs: a `mutation` group takes over an hour, and a `pre-commit` of another worktree waits for it. A
  command that is not a gate (`pytest` by hand, an engine build) does not take it; run it as `flock /dev/shm/aximem-gpu.lock <command>`.

### The model matrix gate

The server runs the models of the list of [supported models](gpu-models.md#supported-models), and the `model-matrix` gate is
what makes the list true: a model is on `SUPPORTED_MODELS` only when the gate runs it, and `scripts.gen_model_table` refuses to
print the tables of the page while one is missing a fixture. `tests/models` builds the TensorRT engine of each model of
`tests/fixtures/models` on the real GPU, once per fixture, and compares it with the reference recorded in the fixture, which
ONNX Runtime computed on the CPU in fp32 from the same file:

* an embedder: the start-up line and the resolved profile (pooling, normalisation, prefixes, window, inputs, width), the
  vectors of the stored texts and of the queries against the reference (cosine at least 0.9999), the prefixes (the
  query side and the stored side give another vector exactly where the reference does, so a model without a prefix gives the
  same vector for both), each width a
  Matryoshka model can be cut to and the refusal of any other, a query that ranks its own passage first, the pad token and
  the special tokens of the tokenizer, and the GPU memory of the table;
* a reranker: the start-up line and the profile, the scores against the reference (within 1e-3, a pair beyond the window
  included), the relevant passage above the irrelevant one, the pad token and the special tokens of a pair, and the GPU memory;
* each embedder and reranker pair, end to end on a real Qdrant node: a memory is saved, found by its query and reranked with
  the score of the reranker, and the size limit that the server tells is accepted while one token more is refused. A pair is the
  default embedder with each reranker, and each embedder with the default reranker, so every model runs end to end at least once.

The gate is slow (an engine is built for every model the first time, and again after a TensorRT or model change; it is stopped after
3 hours, `MODEL_MATRIX_TIMEOUT_SECONDS`), so a push runs it only when it touches what the models
depend on, `MATRIX_INPUTS` in `scripts/quality/model_matrix.py`: the embeddings adapters and the table of supported models
(`app/repositories/embeddings/`), `app/config/settings.py`, `app/utils/token_window.py`, the matrix itself (`tests/models/`,
`tests/fixtures/models/`, the recorder and the reference scripts, the gate) and the lock (`pyproject.toml`, `uv.lock`: a
new TensorRT release can change the numbers of every engine). `ONLY=model-matrix git push` or `uv run python -m
scripts.quality gate model-matrix` runs it whatever the push touches. It needs the GPU and Docker and never skips: a machine without
either fails it, and `SKIP=model-matrix` leaves it out on purpose (say so in the pull request). It writes no coverage data,
and the runner of `gpu-ci.yml` does not run it.

### Adding a model

A model is added in one change, which the gate then holds to its reference:

1. **A line in `SUPPORTED_MODELS`** (`app/repositories/embeddings/supported_models.py`), keyed by the id that a user types in
   `EMBEDDING_MODEL` or `RERANKING_MODEL`, with what the model's own files do not say: the prefixes (they are on the card of
   the model, not in its files), the window, the widths a Matryoshka model may be cut to, `logits` of a reranker, `external_data`
   when the weights are in a second file. A model of the default profile (CLS pooling, normalised, no prefix, 512 tokens) needs
   only the repository and the width.
2. **The pins** in `app/repositories/embeddings/tensorrt_model.py`: its revision in `PINNED_REVISIONS` and the SHA-256 of each
   of its files in `PINNED_SHA256`; an entry of `ONNX_SOURCES` (and `PINNED_METADATA_REVISIONS`) when the ONNX export is in
   another repository.
3. **A fixture**: `scripts/record_model_fixture.py` fetches the model, runs the CPU reference over the texts of the matrix
   (`scripts/model_matrix_texts.py`) and writes `tests/fixtures/models/<slug>.json`, with the GPU memory measured on the
   engine. Run it under the lock of the gates (it builds an engine), and give the licence of the model card with `--licence`
   (otherwise the recorder asks the Hugging Face API for it):

   ```bash
   flock /dev/shm/aximem-gpu.lock uv run python -m scripts.record_model_fixture \
       intfloat/e5-small-v2 --kind embedder --licence mit
   ```

   Read what it wrote: a wrong prefix or pooling in the line is recorded as it is, and only the retrieval pairs of the matrix
   catch it.
4. **Run the gate** (`ONLY=model-matrix` or `gate model-matrix`), and the tables of
   [Supported models](gpu-models.md#supported-models) with `uv run python -m scripts.gen_model_table`, which refuses to print
   while an entry has no fixture (`--preview` prints the models that have one, to look at). Paste the tables into the page.
5. Update [CHANGELOG.md](../CHANGELOG.md) and [changes-from-forgetful.md](changes-from-forgetful.md): a new model is behaviour
   that an operator can see.

### Coverage

`tests` collects branch coverage from `tests/architecture`, `tests/integration` and `tests/e2e`, one data file for the
tests that hold the GPU or Qdrant and one for the others (the xdist workers write fragments that `pytest --cov` combines);
`e2e-qdrant` collects the cluster run into a data file of its own (the two gates run at the same time, so they cannot
append to one file); `coverage` combines the three files and then fails below 100 % for all of them together. In a stage it takes
only files written since the stage began, so a gate left out with `SKIP` does not leave old data that would cover new code.
Every Qdrant path the cluster suite alone reaches (failover between nodes, the per-node check) is meant to be covered
by single-node tests with injected faults too, so the cluster suite is a second proof of them; whatever only
the cluster run covers is left untested without it, so `coverage` fails too, because untested code cannot be called covered.
Without Docker `e2e-qdrant` itself fails.
Branch coverage runs with `parallel = true` and `concurrency = ["thread"]` and also follows subprocesses.

In parallel mode every measured process writes its own `.coverage.<host>.pid<N>.<random>` fragment, and
`coverage combine` merges the fragments into one data file. `[tool.coverage.run] data_file` puts that data file
and its fragments in `.coverage-data/` (ignored by Git, semgrep, trivy, Qodana and radon), so nothing
named `.coverage*` is written to the repository root, not even by an interrupted run. `pytest --cov` combines
when it finishes; `tests` and `e2e-qdrant` start with `coverage erase` on their own data file
(`COVERAGE_FILE=.coverage-data/<gate>/.coverage`), which removes it and any leftover fragments next to it, and
`coverage` writes the combined file the configuration names, `.coverage-data/.coverage`.
To merge fragments by hand, run `coverage combine --append`; to start over, delete `.coverage-data/`.

### Package contents

The AGPL release is Aximem's Python source. The model weights, the TensorRT engines built from them and the NVIDIA
libraries have licenses of their own ([GPU models](gpu-models.md#licenses-of-the-models-and-libraries)): the user fetches
them, and none of them may be in a package. The `package` gate builds the wheel and the sdist with `uv build` in a copy of the
files a build picks up (`git ls-files --cached --others --exclude-standard`: the tracked files and the untracked ones git does
not ignore, so a model file left in `app/` is in the copy and the repository stays free of the version file the build
writes; `SETUPTOOLS_SCM_PRETEND_VERSION` stands in for the git history that the copy lacks), then holds both to an allow-list:

- under `app/` and `main.py` only `.py` files, each at most 256 KiB, none with a NUL byte (a weights file renamed to `.py`);
  anything else is named for what it is when its name says so (model weights: `.onnx`, `.safetensors`, `.pt`, `.bin`, `.gguf`
  and others; a TensorRT engine: `.engine`, `.plan`, `.trt`; a native library: `.so`, `.so.N`, `.dll`, `.dylib`, `.pyd`;
  a tokenizer or model file such as `tokenizer.json`, `vocab.txt`, `manifest.json`) and otherwise as "not Python source";
- in the wheel, nothing outside `app/`, `main.py` and the `.dist-info` directory (`METADATA`, `WHEEL`, `RECORD`,
  `entry_points.txt`, `licenses/*`), and `Root-Is-Purelib: true` with `-none-any` tags, so no native library can be inside;
- in the sdist, only the top-level names that `[tool.hatch.build.targets.sdist] include` lists, plus `PKG-INFO`,
  `pyproject.toml` and `.gitignore` that hatchling writes;
- each artefact at most 2 MiB; the largest file of the source tree is 35 KB and the wheel is about 250 KB;
- `License-Expression` and `License-File` in `METADATA` or `PKG-INFO` equal `license` and `license-files` of
  `pyproject.toml`, and both license files are in the artefact.

`MAX_MEMBER_BYTES` and `MAX_ARTEFACT_BYTES` in `scripts/quality/package.py` are the caps: raise one on purpose when the source
grows, never to let a model through. A new kind of file in the package, `py.typed` for example, is refused until the
allow-list in the same module names it: say why in the commit.

`pre-commit` runs the gate when a staged file is `app/`, `main.py`, `pyproject.toml`, `README.md`, a license file or the gate
itself (otherwise it reports `SKIP`); `pre-push` and the `ci` stage always run it. The `smoke-test` job of `ci.yml` runs it
after the locked environment is installed, and `publish.yml` runs `python -m scripts.quality dist-check dist` on the
signed files of the release before the upload to PyPI, which cannot be taken back. `dist-check <dir>` checks any directory
that holds one wheel and one sdist, for example a package you built by hand before you upload it.

### The wheel gate

`package` reads what the wheel holds; `wheel` uses it, the way a user does. Everything happens in a temporary directory,
never in `dist/` (which the release flow checks and signs) and never in `.venv`: the gate refuses an environment inside
the repository. It builds the package as `package` does, then stops at the first step that fails:

1. `uv lock --check`: `uv.lock` is current with `pyproject.toml` (the hooks run `uv run --frozen`, which never checks it);
2. `twine check` on the wheel and the sdist (metadata and the README as it renders), `twine` pinned in the `dev` group;
3. `check-wheel-contents` on the wheel, `check-wheel-contents` pinned in the `dev` group, with `W005` and `W009` ignored
   (`WHEEL_IGNORE` in `scripts/quality/wheel.py`, with the reasons: the top-level package is called `app`, and the wheel
   holds the package and the `main.py` module that the console script points at). Duplicate files (`W002`) are not ignored:
   the tool cannot ignore one path, and the package markers `__init__.py` that hold the notice of the license each hold a
   docstring of their own, so no two files of the wheel are identical;
4. a clean environment: the locked dependencies without the dev group, the project and `tensorrt-cu13-libs`
   (`uv sync --locked`, so the TensorRT packages come from NVIDIA's index as `uv.lock` records), the wheel on top
   (`uv pip install --no-deps`), then `aximem --help` and `import main` from another directory, in isolated mode, so the
   installed wheel is what runs and not `app/` of the checkout;
5. the resolution of the wheel's own metadata with the extra index that the README documents (`uv pip compile`,
   nothing is downloaded): the wheel names the TensorRT packages without an index and PyPI holds placeholders for two of
   them, so the three packages must come from NVIDIA's index and the libraries as a wheel. The index URL and the package
   names are read from `[tool.uv.index]` and `[tool.uv.sources]`.

The gate needs the network (PyPI and `pypi.nvidia.com`) and `uv`, and fails without them. It runs in `pre-push`, in the
`ci` stage and in the `smoke-test` job of `ci.yml`. `python -m scripts.quality wheel-check <dir>` runs steps 1 to 5 on a
directory that holds one wheel and one sdist built elsewhere; `scripts/check-package.sh` calls it on the `dist/` of a
release, so the release flow and the gate run the same code.

### Snapshots

The snapshot tests pin the public surfaces that must not change by accident. A changed snapshot is a
contract change: review the diff in Git, then refresh deliberately.

| Surface | Test | Snapshot directory |
|---|---|---|
| CLI argument tree, settings defaults (built from code defaults, ignoring the environment and dotenv files; credentials, the fields whose name ends in `KEY`, `SECRET`, `TOKEN`, `PASSWORD`, `CLIENT_ID` or `HASHES`, and the build-derived `SERVICE_VERSION` are masked), the layout of the Qdrant collections (vectors, shards, replicas, payload indexes) and the types of the stored payload | `tests/integration/test_snapshots.py` | `tests/integration/__snapshots__/test_snapshots/` |
| MCP meta-tool signatures, discovered tool catalogue, HTTP route table | `tests/e2e/test_snapshots_e2e.py` | `tests/e2e/__snapshots__/test_snapshots_e2e/` |

```bash
uv run pytest -m snapshot                     # what the gate runs
uv run pytest -m snapshot --snapshot-update   # rewrite the snapshots, then review `git diff`
```

Adding a setting, CLI flag, route, tool, collection or payload field changes a snapshot, which is expected;
commit the refreshed files with the change that caused them.

### Memory budgets

`tests/e2e/test_memory_budget_e2e.py` (marker `memory`) seeds memories through the MCP tools and
holds `@pytest.mark.limit_memory` budgets (bulk create, query with reranking). The TensorRT embedder and
reranker engines are loaded before the measured section, and the budgets are generous multiples of the measured peak so they fail on a
leak or an accidental full-table load, not on noise. Without `--memray` the tests run as ordinary smoke
tests: pytest-memray starts its tracker for any test with the marker, and a stopped tracker aborts the next `Decimal.from_float`
(pytest 9.2's `approx` calls it), so `tests/memory_budget_support.py` takes the marker off unless `--memray` is given. On Windows the gate is skipped because memray is not available there. Change a budget only with the
new measurement in a comment next to it.

### Fuzzing

The Atheris harnesses of `fuzz/` ([Fuzzing](fuzzing.md)) are not a gate of their own: a long fuzzing run is a command the
contributor starts, and nothing runs one continuously. What the gates do with them is fixed so that they cannot rot.
`tests/integration/test_fuzz_targets.py` runs every harness for 300 inputs with a fixed seed, so the `tests-fast` gate (in
`pre-commit`) and the `tests` gate (in `pre-push`) fail when a harness stops working or a property it checks stops
holding, and when the table of harnesses in [fuzzing.md](fuzzing.md) and the directory differ. `fuzz/` is in the path lists of
`ruff`, `bandit`, `semgrep`, `vulture`, `radon`, `mypy` and `pylint`; it is outside the coverage report, in neither the wheel
nor the sdist, and its test file is left out of the mutmut run (it starts child processes). `atheris` is pinned in the `dev`
group for Linux x86_64 only, the one platform with a build for Python 3.14. A new harness is `fuzz/fuzz_<target>.py` with a
row in the table of `fuzzing.md`.

### Mutation testing

`mutation` runs `mutmut` over the functions that a change touched, in every `pre-push`. A run over the whole of `app/`
produces roughly 33,000 mutants and is not practical, and neither is one over every module of a large change (a change of
25 modules and 7,800 lines is about 8,000 mutants, 15 to 18 hours of the GPU), so the gate always needs a scope. By default
it is `MUTATION_SCOPE=functions`: the functions of the `app/` files that the branch adds to the remote `dev`, and no other
function of those files.

* The files are the `app/` files that the branch adds to the remote `dev` (the default for `pre-push` and a plain
  `gate mutation`). The base is the commit where the branch left `dev` of its upstream's remote, else of the remote being
  pushed to (the hook names it in `QUALITY_PUSH_REMOTE`), else of `origin`, so the files are the ones the pull request into
  `dev` changes, however often the branch was pushed and even when it merged `dev` in; fetch first, or an old `dev` makes the
  list longer. For `dev`, `staging` and `main` themselves, and when no remote `dev` is known: the upstream of the branch, else
  `main` of the remote being pushed to, then `origin/main`, and without that, `HEAD~1`. `MUTATION_BASE` names the base
  outright (a commit or a ref; the runner sets it to the base of its event). Or the `app/` files named with `--staged` or
  `--files`.
* A function is changed when a line of it, from its first decorator to its last line (its docstring and a function inside it
  included), is one that the working tree adds or edits since that base (`git diff -U0`, renames followed), or when the
  push removes a line from inside it. A function that the push deletes, a blank line or a comment between two functions and a
  file that was only moved select nothing. mutmut mutates the functions of a module and the methods of its classes and nothing
  else (a function that is defined inside another is part of it, and so is a method of a class inside a class: neither is
  named alone), so a change to a module-level constant, an import or a class attribute selects no function: mutmut would not
  mutate it either. mutmut also leaves a decorated function alone (a `@staticmethod` or `@classmethod` excepted), so a
  change to one of those selects a pattern that matches no mutant.
* Each changed function is one mutmut pattern: `app.utils.token_window.x_memory_token_limit__mutmut_*`, and
  `app.mod.xǁClassǁmethod__mutmut_*` for a method (`__init__.py` is the package). The gate says the scope and how many
  patterns it has (`mutation: 37 function patterns (scope: functions)`), in its output and in each of its failures.
* The `app/` files named with `--staged` or `--files` use the lines that changed in them since the base, committed or not;
  one that has no changed line (named on purpose) is taken whole: every function.
* A file that the change touches and that no longer parses (or cannot be read) fails the gate and names the file, instead of
  being left out.
* `MUTATION_SCOPE=modules` mutates the whole of each changed module, as the gate did before: every function of it, so it also
  fails on a survivor that an earlier change left in a function the push does not touch. Any other value of `MUTATION_SCOPE`
  fails the gate and names the variable.
* An explicit `MUTATION_TARGETS`, a space-separated list of mutmut name patterns such as
  `MUTATION_TARGETS='app.utils.*'`, which wins over both scopes (and over `MUTATION_BASE`).

The scope is narrower than a module on purpose, and it loosens the gate in one way: a surviving mutant in a function that the
push leaves alone, in a module that it changes, no longer fails the push (it did when the whole module was mutated). The first
push that changes that function mutates it again and must leave no survivor in it. Everything else holds: the tool is mutmut,
no survivor is tolerated by default (`MUTATION_MAX_SURVIVORS`), and the cap of one run is the same.

With no `app/` module in the diff and no `MUTATION_TARGETS` it reports `SKIP`, and the stage says so; so it does when the diff
changes `app/` modules but no function of them (the message says so and names `MUTATION_SCOPE=modules`), and when mutmut makes no
mutant at all of the changed functions (decorated, abstract or empty ones; the same mistake in `MUTATION_TARGETS` or in the
scope `modules` still fails); a diff that git
cannot make (a root commit has no `HEAD~1`) fails the gate with git's message instead of reading as no change. The gate allows one `mutmut run` 24 hours (`MUTATION_TIMEOUT_S`, see below); surviving mutants in the
targets above `MUTATION_MAX_SURVIVORS` (default 0) fail it. The gate asks `mutmut results --all true` for every status and counts as a survivor each targeted mutant that is not "killed" (survived, timeout, no tests, suspicious, skipped, caught by type check, segfault, interrupted); a targeted mutant that is "not checked" (mutmut never tested it) fails the gate whatever `MUTATION_MAX_SURVIVORS` says, and so do a `mutmut results` that exits with an error and a listing without a single mutant, which would otherwise read as "nothing survived". Mutants outside the targets (another function of a changed module too) are ignored whatever their status. `[tool.mutmut]` selects `tests/architecture` and `tests/integration` (which need Docker for their Qdrant node, like the
other suites) as the tests that must kill a mutant
and leaves `app/_version.py` unmutated. The tests run in a sandbox (`mutants/`) that holds only `app/`, `tests/` and the
`also_copy` paths; a selected test that reads another path from the repository root fails there and takes mutmut's baseline
run with it, which is why `.githooks/`, `.github/`, `.env.example` and `CHANGELOG.md` are copied and why
`tests/architecture/test_mutation_sandbox.py` checks every root path the selected tests name (after `ROOT /`, or as a string that names a file in a test module that finds the root). A test that lists the
members of a class under `app/` must skip the names containing `__mutmut_` (mutmut adds its originals and mutants to a
mutated class, see `protocol_methods` in `tests/integration/test_tenant_chokepoint.py`). A test that starts a Python child outside the sandbox is left out in `[tool.mutmut]` (`--ignore`, `--deselect`): the instrumented `app/` cannot find mutmut's config there. The workers fork from a fork server that has not started CUDA (`process_isolation`) and are at most three (`MUTATION_WORKERS` in `scripts/quality/testing.py`), since each holds the TensorRT engines on the GPU. A worker ends with `os._exit`, which skips pytest's clean-up of its temp directory, so `[tool.mutmut]` sets `tmp_path_retention_policy=failed` and `tests/conftest.py` removes the base temp directory when a session ends under mutmut (without both, thousands of mutants keep the Qdrant backups their tests wrote). `tests/__init__.py` gives every test process a `XDG_CONFIG_HOME` of its own, because a mutant that ignores the `--env-file` of a test would otherwise write `AXIMEM_SERVER` to the settings file of the user, and every CLI test after it would fail on a server that does not exist. The gate also gives the whole `mutmut run` a data directory of its own: `XDG_DATA_HOME` names a temporary directory (`aximem-mutation-data-*` in `$TMPDIR`) whose `aximem/models` mirrors the model cache of the user, with real directories, the files up to 1 MiB (manifests, fingerprints, locks) copied and the large ones (`model.onnx`, `engine.plan`) as links, and removes it when the run ends, however it ends. The tests load the real models and TensorRT engines from there, so nothing is downloaded or built again, but a mutant that changes a path constant (the directory name of a model, the fingerprint of an engine) writes beside them, and the engine cache removes every fingerprint but its own, so without the mirror a run left directories of 128 MB each in `~/.local/share/aximem/models` and could remove the engine that the next run loads. A mutant that changes such a path now downloads the model and builds the engine again inside the temporary directory, which can take a few GB of `$TMPDIR` and a few minutes for each such mutant that no test kills first. A failed GPU preflight ends a pytest run with exit code 2, which mutmut books as "check was interrupted by user" (never "killed"), so inside a mutmut worker (`MUTANT_UNDER_TEST` is set) `tests/gpu_preflight.py` exits with 1 instead, and a mutant of `probe_gpu` that fails the preflight is killed; mutmut's clean run goes first and stops the gate when it fails, so a machine whose GPU is unusable never reaches a mutant. No workflow runs the gate: the
tests it selects need the GPU and Docker, so it is a gate of the pre-push hook only. On a checkout of
`main` that is level with its upstream the diff is empty, so give it a scope of its own, for example
`MUTATION_TARGETS='app.utils.* app.config.*' MUTATION_MAX_SURVIVORS=50 git push`, and lower the tolerated survivors as
mutants get killed. A push of a long branch can take hours, so the cap of one `mutmut run` is 24 hours by default
(`MUTATION_TIMEOUT_S`, in seconds, changes it: `MUTATION_TIMEOUT_S=172800 git push` allows two days). It must be a positive whole
number up to 2147483 (the longest wait that `subprocess` accepts, about 24 days); any other value fails the gate and names
the variable, and the gate never falls back to the default. A run that reaches the cap fails the push: the gate stops `mutmut`
and the test workers it started and reports `mutation exceeded <cap> s`, with the ways out: a higher `MUTATION_TIMEOUT_S`,
a scope of its own (`MUTATION_TARGETS`), or `SKIP=mutation git push` once, said in the PR description. The first push of a
branch that changes most of `app/` (dozens of modules, tens of thousands of mutants) is the one that can reach it, and a
rerun resumes: the mutants already tested stay in `mutants/` (git-ignored), and a rerun continues from them while the code
and the files the tests read are unchanged; `rm -rf mutants` starts over.

A mutant that mutmut stops is a `timeout`, and the gate counts it as not killed. The limit of one mutant is (the estimated time of its tests + `timeout_constant`) x `timeout_multiplier` seconds of wall clock, and the estimate is the time of the tests alone: a worker also collects the suites and starts CUDA before its first test (`forkserver_warmup = "none"`), which takes longer when every core runs a worker. `[tool.mutmut]` sets `timeout_constant = 10.0` for that (the default is 1.0, which is 16.5 s for tests of 0.1 s); a mutant that hangs, such as an infinite loop, still ends as a timeout, later. A timeout that repeats on a mutant, not on a different one each run, is a test that is missing: a mutant that makes OpenSSL ask for a passphrase on the controlling terminal waits for a keystroke when a terminal is at hand, so the tests of `app/config/tls.py` replace `ssl` and check what `load_cert_chain` receives (`test_tls_edge_cases.py`).

## Dependency findings

This is the policy for findings of software composition analysis: a known vulnerability in a locked dependency, and the
license of a dependency. It says which part is automated and which part is a duty of the maintainer, because the two
differ. Vulnerabilities in the lock file are scanned by the `trivy` gate on every push; the licenses of dependencies are
read by a person. The lead maintainer, the only maintainer, decides ([GOVERNANCE.md](../GOVERNANCE.md#decisions)); nobody
is named to take over when the lead is unavailable ([GOVERNANCE.md](../GOVERNANCE.md#if-the-lead-is-unavailable)). The
times below are the lead maintainer's targets, not guarantees, as in [SECURITY.md](../SECURITY.md#what-to-expect).

Two more checks read the same lock file and the same accepted-findings file. The `malware` gate fails on a locked package
that is a known malicious package ([Malicious dependencies](#malicious-dependencies)), and the `vex` gate holds the
OpenVEX document to the findings that were accepted ([Vulnerabilities that do not affect
Aximem](#vulnerabilities-that-do-not-affect-aximem-vex)). Together with `trivy` they are the automatic evaluation of every
change against this policy (OSPS-VM-05.03): a change that breaks it turns the `trivy` job red.

### What is scanned

The `trivy` gate runs `trivy fs` over the checkout with `trivy.yaml` and `.trivyignore`. Its vulnerability scanner reads the
lock files: `uv.lock`, which locks every Python dependency, direct or transitive, to a version with hashes, and the
`package-lock.json` of the test harness image. It reports HIGH and CRITICAL findings that have a fixed version, and no others
(`severity` and `ignore-unfixed` in `trivy.yaml`). The database is fetched or refreshed at the start of a run, so a new
advisory against an unchanged lock file turns the gate red on the next run that refreshes the database (always in CI; a local
run reuses a database that is less than a day old). Three limits:

* No workflow is scheduled (`test_no_workflow_is_scheduled`), so the gate runs on a push, a pull request or a manual run of
  `quality.yml`. Between pushes the lock file is watched by Dependabot, whose security updates are enabled for the
  repository, a setting that is not a file in it ([security](security.md#supply-chain)).
* The scan does not cover the GitHub Actions, which are pinned to commits and updated through Dependabot pull requests, and
  it does not see which versions an installer picks for the dependencies of a dependency when a user installs the wheel: the
  wheel pins Aximem's own dependencies, not theirs.
* It checks no license: `scan.scanners` of `trivy.yaml` lists `vuln`, `secret` and `misconfig`, and no license scanner.

### Vulnerabilities

The threshold is a finding of severity HIGH or CRITICAL that has a fixed version. From there up it blocks, and the gate
enforces it. Below it, or without a fix, a person decides, as the table says. Severity is the one that the Trivy database
gives the finding.

| Finding | What the policy requires | Who checks |
|---|---|---|
| HIGH or CRITICAL, with a fixed version | It blocks. It is fixed before the change is merged and before any release: bump the dependency to the smallest release that carries the fix (`uv lock --upgrade-package <name>`), run the tests, and name the advisory in the Security section of [CHANGELOG.md](../CHANGELOG.md). There is no waiting period | Automated: the `trivy` gate. It refuses a push in the `pre-push` hook and turns the `trivy` job of `quality.yml` red. No pull request, the maintainer's own included, merges while that job is red ([CONTRIBUTING.md](../CONTRIBUTING.md#code-review)); the hook is the first line of defence, not the only one, and `--no-verify` or `SKIP=trivy` skips only the hook ([Bypassing, deliberately](#bypassing-deliberately)). A release stops on it (see [Before a release](#before-a-release)) |
| MEDIUM, with a fixed version | It does not block. The lead maintainer reads the advisory within 30 days of the alert and decides whether Aximem is affected, that is, whether the vulnerable code can be reached through a documented use of Aximem. Affected: the bump is required and ships in the next release at the latest. Not affected: the bump is taken with the next regular update (Dependabot opens its pull requests weekly) and the reason is written in the issue or the pull request | Maintainer duty. Dependabot alerts and security updates, and the Vulnerabilities check of the Scorecard run on `main`, report these findings; no gate does |
| HIGH or CRITICAL, without a fixed version | `trivy` does not report it. The lead maintainer reads the advisory within 14 days of learning of it, the time that [SECURITY.md](../SECURITY.md#what-to-expect) allows for deciding on a report, and decides whether Aximem is affected. Affected: it is handled as a vulnerability report ([SECURITY.md](../SECURITY.md#what-happens-next)), with a workaround written in the Security section of the changelog, and the release waits or names the finding there. Not affected: the reason is written in an issue, and the finding is read again when a fix is out, when it falls under the first row | Maintainer duty, from the same reports |
| LOW, with a fixed version | It does not block and has no deadline: the bump is taken with the next regular update | Maintainer duty, from the same reports |
| MEDIUM or LOW, without a fixed version | Nothing until a fix exists; then the second or the third row | Maintainer duty |

This is how six MEDIUM advisories against `fastmcp`, `mcp` and `opentelemetry-api` were handled in October 2026: the Scorecard
check and OSV-Scanner listed them and the gate had not stopped on them, so the lock file moved to the smallest releases that
carry the fixes, and the Security section of the changelog names each advisory.

**An exception.** A fixed HIGH or CRITICAL finding is ignored only when a bump cannot fix it now, or Aximem is not affected by
it: the fix needs a release that breaks Aximem or the pinned TensorRT set (bumped by hand, see [GPU models](gpu-models.md)), or
the finding is in code that Aximem never loads. That a bump is inconvenient is not a reason. The entry goes in `.trivyignore`,
with the reason in a comment on the line above and the review date as the expiry of the entry:

```
# <package> <version>: why Aximem is not affected, or why the fix cannot be taken yet. Decided <date> by <maintainer>, issue #<n>.
<ID> exp:YYYY-MM-DD
```

`<ID>` is the vulnerability ID that `trivy` prints. Once the date in `exp:` has passed, trivy no longer ignores the ID, so the
gate fails again until a person looks: the dependency is bumped and the entry deleted, or the entry is renewed with a new reason and a
new date. The date is at most 90 days after the day the entry is written. Trivy enforces the date; the `malware` and `vex`
gates enforce the reason and the limit of 90 days as well, and review checks that the reason is true. An entry weakens a gate, so the change that adds one states the reason, and the lead
maintainer decides; nobody else is consulted. `.trivyignore` holds no entry at present. An entry is also explained in the
VEX document, and the `vex` gate fails without that ([below](#vulnerabilities-that-do-not-affect-aximem-vex)).

### Malicious dependencies

A malicious dependency is a package that was published to do harm: to take credentials, to open a way into a machine, to run
code when it is installed or imported, or to be installed by mistake under a name close to another package's. It is not a
vulnerability, which a release can fix. No version of it is acceptable, and the harm is done on the machine that installs it:
the maintainer's, the CI runner's and that of whoever installs Aximem.

**What counts.** A package of `uv.lock` or of the `package-lock.json` of the test harness image (`test_harness/docker`, which
`npm ci` installs), at the version that is locked, that [OSV](https://osv.dev) lists with an identifier that starts with
`MAL-`. These are the advisories of the OpenSSF malicious-packages project, which OSV carries for PyPI and npm. The
gate matches that prefix and nothing else. A vulnerability is the business of `trivy`. A package that nobody has reported is
found by no list, so a pass means that no locked package has been reported as malicious to that project, not that none is.

**What the gate does.** The `malware` gate (`scripts/quality/malware.py`, standard library only) reads `uv.lock` and the
`package-lock.json` of the harness image and asks `POST https://api.osv.dev/v1/querybatch` about every package but Aximem itself
(the root of each lock), with the name, the ecosystem (`PyPI`, `npm` for the second file; the name of an npm package is the
last `node_modules/` segment of its key, scope included) and the locked version, in requests of at most 1,000 packages (the
limit of the API). It follows `next_page_token` until no query has
one, and fails when an answer holds a `MAL-` identifier, printing the package, the version and the identifier. The three
TensorRT packages, which `uv.lock` takes from NVIDIA's index, are asked about by name like the others: the answer is about the
project of that name on PyPI, where a placeholder is published under it.

It does not pass by not looking. It fails, and says why, when:

* OSV cannot be reached: a network error, a timeout (30 seconds) or HTTP 429 or 5xx on each of three tries, with a pause that
  grows between them;
* OSV answers another HTTP status or redirects (a redirect is not followed), or answers in a shape other than the documented
  one: a body that is not JSON or is larger than 32 MiB, a count of results that differs from the count of queries, an
  advisory without a plain-text `id`, a page token that is not a string, or pages that do not end within ten requests. The
  answer is untrusted input: it is decoded as JSON and never evaluated, every field the gate reads is type-checked, and an
  identifier is printed only when it is plain text;
* a package of `uv.lock` comes from a git, path, URL or directory source, or has no version; a package of `package-lock.json`
  has a `link`, or a `resolved` address other than `https://registry.npmjs.org/` (a repository, a file, a mirror), or has no
  version. An advisory names a package of an index, so OSV cannot be asked about it. The gate reports it as
  `UNCHECKED-<name>` and fails, until a person accepts it with an entry in `.trivyignore` (below). Neither lock holds such a
  package today;
* `uv.lock` cannot be read or locks no dependency, `package-lock.json` cannot be read or has no `packages` table (npm 6 wrote
  none; the file must be lockfileVersion 2 or 3), or an entry of `.trivyignore` breaks the rule below;
* the endpoint is not an HTTPS URL (plain HTTP is accepted to a loopback address, which is how the tests stand in for OSV).

**Where it runs.** In the `trivy` job of `quality.yml`, before `trivy`, on every push and pull request; in the `ci` and `pre-push`
stages; and in `pre-commit` when a lock file it reads, `pyproject.toml` or `.trivyignore` is staged. The job is one of the required status
checks of the ruleset of `main` ([release.md](release.md#once-before-the-first-release)), and the gate sits inside it, so the
ruleset needs no new check name. No pull request, the maintainer's own included, merges while the job is red
([CONTRIBUTING.md](../CONTRIBUTING.md#code-review)); the hook is the first line of defence, not the only one, and `--no-verify`
or `SKIP=malware` skips only the hook ([Bypassing, deliberately](#bypassing-deliberately)). The gate fails closed, and the ruleset has
no bypass actor: while api.osv.dev is down every pull request and every release waits. The way out is to re-run the job when the
service is back, not to edit the ruleset. No workflow is scheduled, so a package that is
reported after the last run is found by the next one. The checks of [Before a release](#before-a-release) include the gate:
the `ci` stage and the hook contain it, and the `trivy` job is part of the CI that must be green on the release commit.

**What happens on a finding.** The gate blocks the change, with no waiting period, as for a fixed HIGH or CRITICAL
vulnerability: the change does not merge and no release goes out while a lock file names the package. Then, in this order:

1. Do not install the environment again or run the package. Remove the package, or replace it by another or by a version that
   is not reported (`uv lock --upgrade-package <name>`, or take the dependency out of `pyproject.toml`; for the harness image,
   change `package.json` and regenerate `package-lock.json`, and do not build the image), so that the lock no longer names
   the version.
2. Treat every credential that the CI or the maintainer's machine could have exposed to the package as leaked, from the day the
   version entered the lock: the contents of the git-ignored `.env` file (`QODANA_TOKEN`), the GitHub login, the SSH and
   signing keys and the browser sessions of the machine that ran `uv sync`, and any credential of an operator's host that Aximem
   ran on. Rotate them as [If a credential leaks](security.md#if-a-credential-leaks) says. A hosted run holds no secret and a
   read-only token that ends with the run (`quality.yml` and `ci.yml`), and no PyPI token exists
   ([SUP-3](security.md#supply-chain)); a release is signed in CI by an OIDC identity, not by a stored key.
3. Record it in the Security section of [CHANGELOG.md](../CHANGELOG.md): the package, the version, the advisory and what was
   rotated. When a released version of Aximem pins the package (the wheel pins its own dependencies), handle it as a report of
   a vulnerability ([SECURITY.md](../SECURITY.md#what-happens-next)) and release a version that does not.

The existing time targets stay as they are: the 14 and 30 days of [Vulnerabilities](#vulnerabilities) are for findings that do
not block, and [SECURITY.md](../SECURITY.md#what-to-expect) sets the times for a report about a released version.

**An exception.** OSV withdraws an advisory that turns out to be wrong, and until it does the gate fails. The entry that
accepts a finding is the one of `.trivyignore` described under [Vulnerabilities](#vulnerabilities), the same file and the same
form: the reason in a comment on the line above, the identifier that the gate prints, and the review date as `exp:`.

```
# <package> <version>: why this is not malicious (what was read, where). Decided <date> by <maintainer>, issue #<n>.
MAL-YYYY-NNNN exp:YYYY-MM-DD
```

Only a person who has read the advisory and the package, and found that the report is wrong or that the locked version is not
the affected one, writes it. "Not exploitable here" is not a reason for a malicious package: it runs when it is installed or
imported. The entry for a `UNCHECKED-<name>` package says that the package was reviewed by hand and why it comes from where it
does. Trivy ignores an identifier it does not know, so the two programs share the file without disturbing each other. The two
gates are stricter than trivy about it: an entry without `exp:`, without a reason in the comment directly above it (a blank line
ends the comment), or with a date more than 90 days ahead fails the gate, where trivy would accept it and never expire it. An
entry counts as expired from the start of its date, UTC, as trivy treats it.

### Vulnerabilities that do not affect Aximem (VEX)

`security/aximem.openvex.json` is an [OpenVEX](https://github.com/openvex/spec) v0.2.0 document for the product
`pkg:pypi/aximem`, written by the lead maintainer, Giovanni Manzoni. A VEX statement says whether a vulnerability that a scanner
finds in a component is exploitable in the product. This document holds a statement only for a vulnerability in a component
of Aximem that a person decided does not affect it, and it holds none today: no such decision has been made, `.trivyignore`
has no entry, and the findings that were reported so far were fixed by a bump, not explained away. The document is not generated
from a scan, and no statement is written for a vulnerability that nobody has judged; an empty list is the honest state. It lies
in the repository, outside the wheel and the sdist (the `package` gate keeps it out), and is read at the tag of a release. Trivy is
not pointed at it (`--vex`): an entry of `.trivyignore` is what suppresses a trivy finding, the document is the account of it,
and the `vex` gate keeps the two from disagreeing.

**When a statement is written.** Every time a decision of this policy says "not affected": the MEDIUM and the unfixed HIGH or
CRITICAL rows of the [table above](#vulnerabilities), and the exception for a fixed HIGH or CRITICAL finding or a `MAL-`
advisory. The reason that those rows put in an issue or a pull request goes into `impact_statement` too, with the number of the
issue. For the exception the entry of `.trivyignore` and the statement go in the same commit.

```json
{
  "vulnerability": {"name": "<the ID that trivy or OSV prints>"},
  "timestamp": "<UTC time of the decision, e.g. 2026-01-31T09:30:00Z>",
  "products": [
    {"@id": "pkg:pypi/aximem", "subcomponents": [{"@id": "pkg:pypi/<package>@<locked version>"}]}
  ],
  "status": "not_affected",
  "justification": "<one of the five values below>",
  "impact_statement": "<why Aximem is not affected, in a sentence a reader can check; issue #<n>>"
}
```

`justification` is one of `component_not_present`, `vulnerable_code_not_present`, `vulnerable_code_not_in_execute_path`,
`vulnerable_code_cannot_be_controlled_by_adversary` and `inline_mitigations_already_exist` (the values of the specification).

**What each status may do.** The specification has four. The document may hold a statement of any of them; only one explains
an accepted finding.

| Status | In the document | May explain an entry of `.trivyignore` | The statement needs |
|---|---|---|---|
| `not_affected` | Yes | Yes, when it is the latest statement for that identifier | a `justification` from the list and an `impact_statement` |
| `affected` | Yes, to record that Aximem is affected | No: an entry whose latest statement is `affected` fails the gate, because the document contradicts it | an `action_statement`: the remediation or the mitigation |
| `fixed` | Yes, to record that a release carries the fix | No: when the fix is in, nothing is left to accept and the entry is deleted | nothing more |
| `under_investigation` | Yes, from the day the maintainer starts to read an advisory (the 14 and 30 day targets above) | No | nothing more |

A `justification` belongs to `not_affected` only. The latest statement for an identifier decides, by `last_updated` and
otherwise `timestamp`, as OpenVEX reads a document, and it decides for each package a statement names in `subcomponents`
(the purl without its version; a statement without subcomponents is about its product). An entry of `.trivyignore` accepts
an identifier for every package, so a later `not_affected` for one package does not hide an `affected` for another. To
change a verdict, add a statement with a later timestamp; the old one
stays as the history. A statement is removed only when it was a mistake. When a `not_affected` decision stops being true, add
an `affected` or `fixed` statement, and bump the dependency or take the entry out.

**When a timestamp or a version changes.**

* Any change to the document (a statement added, edited or removed) raises its `version` by one and sets its `last_updated`
  to the time of the change, in UTC (`2026-01-31T09:30:00Z`). `version` is never lowered or reused.
* The `timestamp` of the document, its creation time, and its `@id` never change.
* The `timestamp` of a statement is the time of the decision and is not edited. Editing a statement (a clearer reason) sets its
  `last_updated` and raises its own `version`, which is absent until the first edit and then 1, 2, and so on.
* Every `last_updated` is at or after the `timestamp` next to it, and the `last_updated` of the document is at or after the
  newest statement. No timestamp is in the future, and each carries a zone.

**What the `vex` gate checks.** With the standard library: the shape of the document and of each statement as set out above (the
fields it needs, the values of `status` and `justification`, the timestamps, no unknown field, the product, and for
`not_affected` the component in `subcomponents`); the entries of `.trivyignore` (a date, a reason, at most 90 days ahead); and
that every entry in force, except one for an `UNCHECKED-` package (it names no vulnerability), has a statement, and that the
latest statement for each package it names is `not_affected`. It checks the file as it is: that `version` and `last_updated` were raised with a change is seen in
the review of the diff, not by the gate.

### Licenses

Aximem is `AGPL-3.0-only`; the files derived from Forgetful keep their MIT notice ([Licensing headers](#licensing-headers)).
A dependency is acceptable when Aximem can be used together with it under that license. The license of a dependency is the
one in its package metadata (`License-Expression`, or the license classifier) and, when the metadata declares none, the
license file that the package ships. A package that declares more than one license (`A AND B`) must satisfy the table for each of them, and one that offers a choice (`A OR B`)
for the one that Aximem takes. A dependency of a dependency is checked when the lock file brings it in or changes its license. This is
the project's rule for what it accepts, not legal advice.

| License of the dependency | Rule |
|---|---|
| MIT, BSD-2-Clause, BSD-3-Clause, ISC, Apache-2.0, PSF-2.0, Zlib, 0BSD, Unlicense, CC0-1.0, public domain | Accepted |
| MPL-2.0, LGPL-2.1-or-later, LGPL-3.0 | Accepted for a library that Aximem imports and does not modify |
| GPL-3.0, GPL-2.0-or-later, AGPL-3.0 | Compatible with the AGPL-3.0, but accepted only after the issue that proposes the dependency has discussed it, because the license puts its own terms on the combined work |
| GPL-2.0-only | Refused: it cannot be combined with a work under `AGPL-3.0-only` |
| Any other license that the Open Source Initiative approves | Decided in the issue that proposes the dependency, after checking that the FSF lists it as compatible with the GPL-3.0 |
| No license declared; a non-commercial, field-of-use or source-available license (for example CC-BY-NC, SSPL or BUSL); any other proprietary license | Refused, apart from the NVIDIA libraries below |

The rule applies in full to the runtime dependencies of `pyproject.toml`, which Aximem imports and the wheel names as
requirements. The `dev` and `harness` groups are tools that the maintainer and CI run, not part of any package (the `package`
gate keeps them out of the wheel and the sdist), so a copyleft license does not bind Aximem there (`pylint` is
`GPL-2.0-or-later`, for example); the refused licenses of the last row stay refused.

**The NVIDIA libraries are the one exception.** `tensorrt-cu13`, `tensorrt-cu13-bindings` and `tensorrt-cu13-libs` are runtime
dependencies under NVIDIA's proprietary license. Aximem does not redistribute them: they are not in the repository, the wheel
or the sdist, and the `package` gate refuses a native library and a wheel that is not pure Python ([Package
contents](#package-contents)). The person who installs Aximem fetches them from NVIDIA's package index
(`https://pypi.nvidia.com`), with `uv sync` or with the `--extra-index-url` of the install command in the README, under
NVIDIA's terms. The AGPL covers Aximem's code only. Their license, and the licenses of the models, are in
[GPU models](gpu-models.md#licenses-of-the-models-and-libraries); an image or a wheel of your own that contains them needs
NVIDIA's terms, and Aximem ships none.

**How it is checked: by review, not by a gate.** No tool checks the license of a dependency. The `reuse` gate and
`tests/architecture/test_licensing_headers.py` read the notices of Aximem's own files, and the `package` gate keeps third-party
files out of the package; none of them reads the license of a package that Aximem depends on. A person checks it at two points:

* when a dependency is agreed in an issue, as [CONTRIBUTING.md](../CONTRIBUTING.md#rules-for-code) requires before a
  dependency is added: the issue states the license and where it was read, and the maintainer who agrees the dependency applies
  the table. A dependency with a refused license is not added;
* when a bump is reviewed, a Dependabot pull request or a hand-made one: the reviewer looks in the release notes of the
  dependency for a change of license.

A change of license that nobody reads about is not found until a later review. A locked dependency that turns out to carry a
refused license is removed or replaced before the next release, and a release does not go out with one.

### Before a release

A release does not go out with a finding above the threshold, that is, with a fixed HIGH or CRITICAL finding in a lock file.
The release flow ([release.md](release.md#cutting-a-release)) checks this three times, with nothing to switch off, and keeps
the hooks from being skipped:

1. `scripts/release-pypi.sh` refuses to cut a release when `SKIP` or `ONLY` is set, so the hooks it runs cannot leave `trivy`
   out.
2. CI must be green on `HEAD` before anything is built, and the `trivy` job of `quality.yml` is part of that CI: it runs on
   every push to a branch, has no condition that could skip it, and a red job makes the run red.
3. The preflight gate, `python -m scripts.quality stage ci`, runs `trivy` on the maintainer's machine, and the push of the
   release commit to its branch `release/<version>` runs the `pre-push` hook, which runs it again. The pull request of that
   branch cannot be merged before `trivy` is green on its head, a required check of the rules for `main`.
4. The release guard requires every push-triggered CI run of `main` on the tagged commit, the merge commit of the pull
   request ([What the tag points at](release.md#what-the-tag-points-at)), to be completed and green: in the
   release script before the dispatch, and in the job `verify` of `publish.yml` before the reviewers of the environment `pypi`
   are asked (condition 2 of [What the release guarantees](release.md#what-the-release-guarantees)).

A fixed HIGH or CRITICAL finding makes one of these stop the release before anything is uploaded to PyPI. The fix is a bump
on `main`, as the first row of the table says, and then the release is run again.

The release flow does not check the following, and the maintainer does before cutting a release; this is a duty, not a gate:

* the open Dependabot alerts and the result of the Scorecard run on `main`, which list the MEDIUM, LOW and unfixed findings
  that `trivy` does not (the table above says what to do with each); no script reads the alerts or the score;
* the entries of `.trivyignore`: each is still justified. An expired date fails the gate, but only a person reads the reason;
* the licenses of the dependencies added or bumped since the last release.

The check is also only as recent as its last run: the release runs it in the preflight and in the hook, and CI ran it on the release
commit, but `release.yml` and `publish.yml` run no scan, so an advisory published after those runs is seen by the next run, not by
that release. A vulnerability found in a released version is fixed like
any other: on `main`, shipped as a new version, with no backport ([SECURITY.md](../SECURITY.md#supported-versions)).

## Licensing headers

Aximem is `AGPL-3.0-only`, copyright 2026 Giovanni Manzoni, and derived from Forgetful (copyright (c) 2025 Scott Raisbeck,
MIT License, whose notice is kept in `LICENSE-FORGETFUL-MIT.md`). Every file of the checkout states its copyright and its
license where a reader and a tool can read them, and the `reuse` gate fails a commit, a push and a hosted run when one does
not. This is what the `copyright_per_file` and `license_per_file` criteria of the gold level of the OpenSSF Best Practices
badge ask for.

**Source files carry the notice in the file**: the Python files (tests included), the shell scripts (the files of
`.githooks/`, `scripts/` and the fake tools of `tests/release_support/fake_bin/` included), the workflows and
`.github/dependabot.yml`, and the Dockerfile. The header is the first thing in the file, after a shebang line, and after the
parser directives (`# syntax=`) of a Dockerfile, which must stay first, then one blank line, then the code. There are two forms.
A file that no author of Forgetful has touched:

```
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only
```

A file derived from Forgetful:

```
# SPDX-FileCopyrightText: 2025 Scott Raisbeck
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only AND MIT
```

**Which form a file takes** is decided by two tests. A file takes the second form when either holds, and the first form when
neither does.

1. History. `git log --follow --format=%an -- <file>` names an author other than the maintainer (Giovanni Manzoni). The
   authors of Forgetful in the history are Scott Raisbeck (also as `ScottRBK`), Olivier Berthet, Tristin Stagg and
   Hulkito; `--follow` follows a rename. The last Forgetful commit is `6d0199e` (Scott Raisbeck, 2026-10-18) and every commit
   after it is the maintainer's, so another author means code that came from Forgetful. A file with no commit yet has no
   history and goes to the second test.
2. Overlap, for a file that history does not mark (a module of Aximem that was split off a Forgetful module, a test that was
   copied and changed), which `--follow` cannot see. Take the code lines of the file: the lines of at least 25 characters
   once trimmed that do not start with `#`, `import ` or `from `, each distinct line counted once. Take the same lines of every
   Python file, shell script, workflow and Dockerfile of the Forgetful tree at `6d0199e`. The file is derived when one single
   Forgetful file holds at least 5 of them and they are 25 percent or more of the code lines of the file.

```python
def code_lines(text):
    return {line.strip() for line in text.splitlines()
            if len(line.strip()) >= 25 and not line.strip().startswith(("#", "import ", "from "))}

# `git show 6d0199e:<path>` gives the text of a file of the Forgetful tree
shared = max(len(code_lines(new_file) & code_lines(forgetful_file)) for forgetful_file in forgetful_files)
derived = shared >= 5 and shared / len(code_lines(new_file)) >= 0.25
```

The test is a count of lines, not a judgement of authorship, and was applied as it stands, with one choice that goes the
safe way: three files fell below the threshold (`app/repositories/qdrant/memory_search.py`, 13 of 66 code lines, 20 percent,
shared with `app/repositories/sqlite/memory_repository.py`; `app/routes/mcp/adapters/arguments.py`, 10 of 64, 16 percent, with
`app/routes/mcp/tool_adapters.py`; `tests/integration/test_cli_launcher_arguments.py`, 11 of 73, 15 percent, with
`tests/integration/test_cli_dispatch.py`) and carry the second form all the same, because a header that names Forgetful where
it was not needed does no harm and one that leaves it out where it was needed does. Of the source files, 134 are derived: 121
by history, 10 by an overlap of 25 percent or more (`app/repositories/qdrant/memory_base.py` is the one at exactly 25 percent)
and those 3 by choice. The list of `REUSE.toml` below uses the history test alone, because a document or a data file has no code
lines to compare. A new file takes the first form unless it moves or splits code of Forgetful. The headers carry no e-mail
address. `app/_version.py` is written by hatch-vcs at build time and git ignores it.

**The Forgetful line repeats the upstream notice, word for word, and is neither extended nor split by author.** The MIT
License asks that "the above copyright notice" be kept in copies and substantial portions, and the notice of Forgetful is the
one in its `LICENCE.md` (`Copyright (c) 2025 Scott Raisbeck`), kept in `LICENSE-FORGETFUL-MIT.md`. That file did not change
when Forgetful took commits in 2026, nor when Olivier Berthet, Tristin Stagg and Lenin Mookiah contributed to it: the
project states one notice for the whole of its code. The header therefore carries that notice and nothing else, for three
reasons. The year is the one the owner of the notice chose, and a later year or a range would claim something in the name of a
person who did not; the commit dates of a file in the history are not a statement of copyright. A name taken from `git log`
is not a copyright holder either: the e-mail addresses of the history show that a contributor may have written for an
employer, who would then hold the copyright, and the headers cannot decide that. And a second line would put two notices on
the same code, which differ from the one in the license text. Who wrote what is in the history of Forgetful
(<https://github.com/ScottRBK/forgetful>), which `git log --follow` reads and which is the evidence the rule above uses. A
change of this line is a change of the upstream notice and is made only when Forgetful makes it. The line of the maintainer
(`2026 Giovanni Manzoni`) covers what Aximem added or changed, in the year it did.

**Everything else is covered in `REUSE.toml`**: the documents, the data and configuration files, the lock files, the images and
the dotfiles have no room for a comment, or are generated. Its first annotation names types of files (`**/*.md`, `**/*.json`,
`**/*.toml`, ...) and never a directory, so that a new `.py` file without a header is not covered by accident and fails the
gate; the second lists, by path, the files of that kind that are derived from Forgetful (the history test above), and comes
last so that it wins. `LICENSE` and `LICENSE-FORGETFUL-MIT.md` are license texts and keep their own. A new document needs no
change in `REUSE.toml`; a new kind of file does.

`LICENSES/` holds the texts of the two licenses that the files name. `AGPL-3.0-only.txt` is the text of `LICENSE`, byte for byte
(the canonical text of gnu.org); `MIT.txt` is the text of the SPDX license list. The licenses of the headers, of `REUSE.toml` and
of `license` in `pyproject.toml` must be the same set. Both annotations of `REUSE.toml` override what a document says about itself
(the License section of `README.md`, a quoted header: that is text, not a notice). A source file that quotes the tags (the tests of
the gate) puts the quotation between the ignore markers of `reuse` (`REUSE-IgnoreStart` and `REUSE-IgnoreEnd` in comments), or `reuse` reads it as the notice of the file.

Two checks hold this. The `reuse` gate proves that every file git sees has a copyright notice and a license, and that every
license named has its text. `tests/architecture/test_licensing_headers.py` proves the rest: every source file starts with one of
the two headers above and no annotation of `REUSE.toml` covers a source file, `LICENSES/AGPL-3.0-only.txt` is `LICENSE`, and the
set of licenses is the same everywhere. Neither can know which form is the right one for a file; that needs the history of git and the Forgetful tree (see above).

```bash
uv run python -m scripts.quality gate reuse
uv run reuse lint-file path/to/new_file.py     # one file, with the reason when it fails
```

`uv run reuse annotate --year 2026 --copyright "Giovanni Manzoni" --license AGPL-3.0-only path/to/new_file.py` writes a header
that the gate accepts, with an empty comment line between the two tags; put the header of a Dockerfile in by hand, below its
`# syntax=` line, because `annotate` writes above it.

## Secrets

`QODANA_TOKEN` is the one secret that a gate needs, and it comes from the first of these that has it:

1. **Infisical**, when the machine has the connection of a machine identity: the `INFISICAL_URL`, `INFISICAL_CLIENT_ID`,
   `INFISICAL_CLIENT_SECRET`, `INFISICAL_PROJECT_ID` and `INFISICAL_ENVIRONMENT` settings that the server reads too (and
   `INFISICAL_SECRET_PATH`, default `/`). The gate asks the folder for `QODANA_TOKEN` and for nothing else: Infisical is used for
   this one secret of the gates. The connection is looked up in the process environment, then in the `.env` of the tree, then in
   the `.env` of the main working tree, so a worktree needs no `.env` and no copy of the token. The identity needs read access to
   the secret's folder and to secret values.
2. **The process environment**, then **the git-ignored `.env`** in the repository root (`.env.example` lists the key name,
   commented out, because an empty value counts as set).

Without any `INFISICAL_*` setting, or when the folder answers and holds no `QODANA_TOKEN`, the gate goes on to the second place.
When the connection is set but cannot be used (only part of it, the server unreachable, the identity refused) the gate **fails
with the cause** and does not use the second place: a refused identity has to be seen and mended, not hidden by an old token in
the `.env`. Nothing the gate prints holds the token, the client secret or what Infisical answered; the token reaches the `qodana` command through its
environment, never a command-line argument. Qodana runs only on the developer machine and no workflow reads a secret. Do not put
the token in `qodana.yaml`.

## Bypassing, deliberately

```bash
SKIP=qodana,trivy git push            # skip named gates once
ONLY=mypy uv run python -m scripts.quality stage pre-commit
QUALITY_FULL=1 git commit             # pre-commit over the whole project, not just staged files
MUTATION_TARGETS='app.utils.*' git push   # mutation testing of these modules instead of the push's diff
MUTATION_SCOPE=modules git push           # mutation testing of the whole modules that the push changes
MUTATION_TARGETS='app.utils.*' uv run python -m scripts.quality gate mutation   # one scoped gate
```

`SKIP` and `ONLY` take comma-separated gate names and apply to stages. `ONLY` runs just those gates of the
stage. `gate mutation` runs the mutation gate on its own. Other knobs: `SEMGREP_PACKS` (the registry packs of semgrep, default `p/python p/security-audit`, needs
network; empty leaves them out), `TRIVY_BIN` (explicit trivy binary; otherwise `PATH`, then the Docker image `aquasec/trivy:<TRIVY_VERSION>`,
pinned in `scripts/quality/security.py` like semgrep and Qodana),
`MUTATION_TARGETS`, `MUTATION_SCOPE`, `MUTATION_BASE`, `MUTATION_MAX_SURVIVORS` and `MUTATION_TIMEOUT_S` (see Mutation testing), and `QUALITY_PUSH_REMOTE` (the remote of the push,
which the `pre-push` hook sets; the base of a branch without an upstream).

A gate left out with `SKIP` is a decision to record in the PR description, not a default, and `git push
--no-verify` skips the whole hook. A gate whose tool is missing (for example no Docker for `e2e-qdrant`) fails with the
reason; leaving it out with `SKIP=e2e-qdrant` makes the `coverage` gate fail if code only that gate reaches is left
untested.

## Maintaining the thresholds

* A tool is never loosened to make a change pass: a rule group of `ruff.toml`, a `mypy` flag, the `pylint` score and
  `filterwarnings = error` stay on, and a finding is fixed in the code. A new `# noqa`, `type: ignore` or `ignore:` warning
  filter names one rule or one message and gives its reason on the same line; a rule that has to go off for the whole
  project is listed in `ruff.toml` with its reason and the count of findings.
* The caps of `code-caps` are never raised and the baseline never grows: `--update-baseline` refuses an entry that is new or higher
  (see [The code-caps gate](#the-code-caps-gate)), and `--allow-growth` is for the first baseline and for a justified move, named
  in the commit.
* Coverage must stay at 100 %. Use `# pragma: no cover` only for code that cannot execute in any
  supported configuration, with a one-line reason. `[tool.coverage.report]` already excludes
  `TYPE_CHECKING` blocks, `@overload`, `raise NotImplementedError`, bare `...` bodies and the
  `__main__` guard; `app` and `main.py` currently use no `pragma: no cover` at all.
* New vulture false positives go into `vulture_whitelist.py` with a comment naming the consumer
  (framework hook, pydantic field, route registration). Run `uv run python -m scripts.quality gate vulture`
  (or `uv run vulture`) to list them as `file:line: unused name (NN% confidence)`, delete genuinely dead
  code instead of listing it, and put names that apply to a whole class of code (validators, route
  decorators, framework hooks) into `[tool.vulture]` `ignore_decorators` / `ignore_names`
  rather than the whitelist. The whitelist is only parsed by vulture, never imported or executed, and
  vulture does not scan `tests/`.
* New semgrep rules live in `.semgrep/aximem.yml` (rule ids are prefixed `aximem-`).
* Fix a bandit or semgrep finding when the code can be made safe (Qdrant writes go through
  `QdrantStore` only). Suppress only code that is safe
  by construction, inline and with the reason on the same line: `# nosec B603 - argv list from
  constants, no shell` or `# nosemgrep: <rule-id> - reason`. Keep the matching `ruff.toml`
  per-file `S` ignore in step, and never add file-level skips to `[tool.bandit]`.
* A shellcheck finding is fixed in the script. Where a directive is right, `# shellcheck disable=SC<code>` goes on the
  line above the command with the reason after it (a sourced settings file, `scripts/lib/project.sh`, carries a
  file-level `shell=` and `disable=SC2034` because its variables are read by the files that source it); an
  actionlint finding is fixed in the workflow. Both tools are pinned in the `dev` group: bump `shellcheck-py` or
  `actionlint-py` there (`uv lock --upgrade-package <name>`) and fix what the new version reports in the same change.
* A new check of the project is a new gate: register it in `scripts/quality/registry.py`, put it in the stages that
  reach it (`pre-commit` when it is cheap and works offline, always `pre-push`, and `ci` when it needs neither a GPU nor
  Docker), pin its tool in the `dev` group and add a row to the tables above. A check that only a workflow, a script or a
  person runs is not accepted.
* The same convention applies to the other linters: `# noqa: <code> - reason` for ruff,
  `# type: ignore[<code>]` with a reason for mypy (`warn_unused_ignores` flags stale ones; the code base has two: one on a class that
  comes from a package without type information, the logger base class of `tensorrt`, and one on `_field_name` in
  `app/config/settings.py`, where pydantic types `field_name` as optional; `tokenizers` had a third until it shipped its own
  type information in 0.23). The code base
  uses no inline pylint disables; a noisy check is disabled once, with a comment, in
  `[tool.pylint."messages control"]`. The members of the native modules `tensorrt` and `cuda.*` are not checked
  (`ignored-modules` in `[tool.pylint.typecheck]`, the counterpart of the mypy override): they are filled in at
  import, so with them installed pylint called every attribute missing and a commit of a few files that touched
  `tensorrt_runtime.py` fell below the 8/10 score on errors that were never real.
* Bump trivy in three places together: `TRIVY_VERSION` in `scripts/quality/security.py` (the Docker image tag follows
  it), and `TRIVY_VERSION` and `TRIVY_SHA256` in the `trivy` job of `quality.yml` (the hash of
  `trivy_<version>_Linux-64bit.tar.gz` is in `trivy_<version>_checksums.txt` of the release). A test fails when the
  version of the workflow and of the gate differ. The vulnerability database is fetched on every run, so a new advisory
  against a locked dependency fails `trivy` without a code change: bump the dependency (`uv lock --upgrade-package <name>`),
  do not ignore the advisory. The one case for an entry in `.trivyignore`, and how it is recorded, is in
  [Dependency findings](#dependency-findings).
* Raise the Python version (`quality.yml`, `ci.yml`, `pyproject.toml`
  `requires-python`, classifiers and the mypy, pylint and ruff targets, `.python-version`, `flake.nix`,
  the test harness Dockerfile) together.
