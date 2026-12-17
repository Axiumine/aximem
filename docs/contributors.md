# Contributing to Aximem

This guide covers testing and CI workflows for contributors. How to report a bug, send a pull request and which hardware
Aximem supports (NVIDIA only; Apple silicon only as a pull request of an MLX backend) is in
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Architecture

Before changing code, read the [architecture overview](../architecture.md).
The [detailed class map](assets/mycelium_class_diagram.md) is supporting material and a historical
snapshot of an older revision (last exported 2026-10-08, before the graph, repository and tool-adapter
restructuring); use the overview's advisories to read relevant sections rather than the whole file,
and trust the overview and the source where they differ.

Run `uv run pytest tests/architecture/` before submitting code changes; CI runs the same check.
It checks imports, verifies that every `app` module is scanned, and proves each rule rejects
forbidden dependencies; see [the rules and validation notes](dev/architecture-tests.md).

After major code changes, check whether the architecture diagram or explanations need updating.
Update them when the architecture has changed; small changes do not require regeneration.
Preserve reviewed explanations that remain accurate. Keep the overview at most 500 lines,
with no column-width limit, including Mermaid statements.

You do not need Mycelium to contribute or update the overview. If useful, the optional
[Mycelium architecture skill][mycelium-architecture] and [map-generation skill][mycelium-mermaid]
are published in [ScottRBK/mycelium][mycelium]. When refreshing the generated backup, run fresh
analysis, keep the JSON outside the repository, and export full detail to
`docs/assets/mycelium_class_diagram.md` with `--max-classes 1000`, `--test-path tests`, and
`--test-path test_harness/runs`. Verify nonempty diagrams and repeat-export consistency.

[mycelium]: https://github.com/ScottRBK/mycelium
[mycelium-architecture]:
  https://github.com/ScottRBK/mycelium/blob/master/skills/mycelium-architecture/SKILL.md
[mycelium-mermaid]:
  https://github.com/ScottRBK/mycelium/blob/master/skills/mycelium-mermaid/SKILL.md

## Quality gates and Git hooks

Install the toolchain and hooks once:

```bash
uv sync --locked --all-extras --dev
uv run python -m scripts.quality install     # sets core.hooksPath to .githooks
```

The `commit-msg` hook enforces the commit message format (`[🤖 ]<type>(<scope>): <subject>`); see the
Hooks table in [docs/quality-gates.md](quality-gates.md#hooks).

`pre-commit` checks staged files (lint, shell scripts and workflows, import boundaries, security, dead code, complexity,
types, architecture tests, the package, snapshots, fast tests); `pre-push` runs the full pipeline: the
same static gates over the whole project, trivy, malware and vex (the malicious-package check asks api.osv.dev) and the wheel (it installs the locked dependencies, so it needs the network),
the architecture, integration and end-to-end suites with coverage (they start a real Qdrant
node in Docker), the three-node Qdrant cluster e2e (Docker), **100 % combined coverage**, memory budgets (memray), the
model matrix (every supported embedder and reranker against its CPU reference, when the push touches the models; to add a
model see [Adding a model](quality-gates.md#adding-a-model)),
Qodana and mutation testing of the `app/` modules that the push changes (the slowest gate: one run is stopped after 24
hours, `MUTATION_TIMEOUT_S` changes the cap, and a run that reaches it fails the push and resumes on the next one; a branch
that changes most of `app/` can also be scoped with `MUTATION_TARGETS` or left out once with `SKIP=mutation`, noted in
the pull request).

**The `pre-push` hook is the GPU gate.** Hosted CI has no GPU, so hosted CI runs the
static gates only (below); the maintainer's self-hosted runner (`gpu-ci.yml`, [ci-runner.md](ci-runner.md)) runs the GPU gates for
pull requests from branches of this repository, and never for a fork. The suites that run the real TensorRT models and a real Qdrant run on your machine when you
`git push`, and the push is refused when any gate fails, when the machine has no NVIDIA GPU or no Docker daemon
(the suites end the run, they never skip), when a tool a gate needs is missing, or when the pushed commit is not the
checked-out one (check the branch out and push it). Commit before you push: the gates test the working tree. The details
and the tests that prove them are in [docs/quality-gates.md](quality-gates.md#the-pre-push-hook-is-the-gpu-gate).

The Qodana token (`QODANA_TOKEN`) lives in your git-ignored dotenv file (see `.env.example` for the key
name), never in a tracked file. Python 3.14 is the only supported version (`.python-version`).

Every check of the project is a gate that a hook runs: there is no check that only a workflow or a manual command makes.
The two reports that run on GitHub only, CodeQL and OpenSSF Scorecard ([CI/CD Workflows](#cicd-workflows)), are not checks
of the code in that sense: they rate and report, and no hook, gate or merge depends on a finding.
`shellcheck`, `actionlint`, `reuse`, `twine` and `check-wheel-contents` are pinned in the `dev` group and come with the sync above.

Everyday commands:

```bash
uv run python -m scripts.quality stage pre-commit            # what the commit hook runs
uv run python -m scripts.quality gate mypy                   # one gate, whole project
SKIP=qodana,trivy git push                                   # skip named gates once; say so in the PR
ONLY=mypy uv run python -m scripts.quality stage pre-commit  # only these gates
QUALITY_FULL=1 git commit                                    # pre-commit over the whole project
MUTATION_TARGETS='app.utils.*' git push                      # mutate these modules instead of the app/ ones the push changes
```

When a change alters a public surface (CLI flags, settings defaults, routes, MCP tools, collections, payload fields)
the syrupy snapshots fail on purpose: review the diff, then refresh them with
`uv run pytest -m snapshot --snapshot-update` and commit the snapshot files with the change. A new
file, function, class, parameter list or nesting that goes over a cap of the `code-caps` gate fails it; the committed
`.code-caps-baseline.json` lists the older violations and only goes down (`python3 scripts/check_code_caps.py --update-baseline`
after a fix, never with `--allow-growth` unless a commit explains the move). A new
vulture false positive goes into `vulture_whitelist.py` with a comment naming its consumer. Suppress a
bandit or semgrep finding inline with the reason on the same line (`# nosec B603 - argv list, no shell`,
`# nosemgrep: <rule-id> - reason`) and only for code that is safe by construction. The memory budgets
live in `tests/e2e/test_memory_budget_e2e.py` and are enforced under `--memray` (Linux/macOS).
All of this, including the gate list, scoping rules and the cost of the mutation gate, is in
[quality-gates.md](quality-gates.md).

## Running from source

Clone the repository and install the locked dependencies (Python 3.14 and [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/Axiumine/aximem.git
cd aximem
uv sync --locked --all-extras --dev
AUTH_MODE=none uv run main.py   # the server refuses to start without AUTH_MODE, and needs a Qdrant node (QDRANT_URL)
```

**Optional**: Customize configuration by copying the example environment file:

```bash
cp .env.example .env
# Edit .env with your custom values; the example sets AUTH_MODE=none and SERVER_HOST=127.0.0.1
uv run main.py --transport http
```


## Testing Philosophy

We focus on **integration and E2E tests** over unit tests. Tests should cover critical workflows without exhaustive edge case coverage.

### Tests need an NVIDIA GPU

The integration, end-to-end and cluster suites run the real TensorRT embedder and reranker on the
GPU. There is no CPU path, no test-only embedder or reranker, no fake `tensorrt` module and no `gpu` marker
to deselect: a machine without a usable GPU cannot run these suites. Requirements are in [GPU models](gpu-models.md) (driver R580 or
newer, Linux); `uv sync` installs CUDA 13 and TensorRT 11.

Each suite begins with a hard preflight (`tests/gpu_preflight.py`, called from the suite's
`conftest.py` in `pytest_collection_modifyitems`). It ends the pytest run with exit code 2 and the cause, and
runs no test, when no NVIDIA GPU is visible, TensorRT or the CUDA bindings cannot be imported, or
`pytest -n N` asks for more workers than the GPU memory holds (pytest-xdist is a dev dependency; the `tests` and `tests-fast`
gates use it only for the tests that hold neither the GPU nor Qdrant, see
[Two pytest processes](quality-gates.md#two-pytest-processes)). Each pytest process loads its
own engines and holds about 1.3 GiB of GPU memory with the default largest batches (the embedder about 0.58 GiB and the
reranker about 0.69 GiB more, in one CUDA context; about 0.56 GiB more for each extra reranker worker; 4.1 GiB before the
largest batch was a setting). The preflight still budgets 4.5 GiB per process, the size of the engines before then, which is a safe
bound for a larger `EMBEDDING_MAX_BATCH` or `RERANKING_MAX_BATCH` and allows fewer workers than the card holds. The
standalone end-to-end test starts one more server process that loads the same pair, so `-n` is limited to what fits in 90 % of the
card. The suites share one engine of each model per process through the session fixtures `tensorrt_embedder`
and `tensorrt_reranker` in `tests/conftest.py`, so the engines are loaded once per run (under a second each
from the cache, 6 to 9 s when one has to be built). The fixtures return the production adapters with
production defaults (`get_embedding_adapter()`, `get_reranker_adapter()`), so a test that needs real vectors
depends on `tensorrt_embedder` and sets `EMBEDDING_PROVIDER = "TensorRT"`.

What stays a test double, and why:

- HTTP mock transports, SDK clients pointed at in-process fake endpoints and the in-process fake gateway,
  for the remote embeddings adapters (Azure, Google, OpenAI, Ollama, gateway) and `HttpRerankAdapter`: the
  code under test is the client, and a test cannot reach those services.
- Fake adapters in `tests/integration/test_startup_config_wiring.py`: they record which provider
  `get_embedding_adapter` builds for a setting; no vector is involved.
- Fault injection around the real embedder, in `tests/embedding_doubles.py`: `spy_on` wraps it in call
  recorders and a test assigns `side_effect` to make one call fail; `failing_on` fails the n-th call;
  `DelegatingEmbedder` subclasses add latency, a gate, a hook that changes the memory during the call or a
  vector of the wrong width, and still return the real vector; `MigratingEmbedder` changes the vector on
  purpose and fails or stalls at a chosen call inside a child process. The real model never fails or stalls
  on cue, so these cannot be real.
- `NarrowedEmbedder`: the model has one width (384), so tests that change `EMBEDDING_DIMENSIONS` cut the real
  vector to the width under test and scale it back to length 1.
- One malformed batch, a provider that returns one vector too few (the service must fall back to single calls).
- Nothing stands in for storage: the repository under test is the production Qdrant one, on a real node (see
  "Qdrant for the tests" below), because an in-memory stand-in would repeat Qdrant's filter, ordering and
  conditional-write semantics and could pass where the real thing fails.
- Fault injection around the real Qdrant client, in `tests/integration/test_qdrant_cas.py` and `test_qdrant_pool.py`: a client that
  raises what the library raises on a reset connection or a 5xx answer, before or after the write was applied. A real
  node does not fail on cue.
- Recorders and spies that delegate to the real reranker (to observe the candidates a search sends it);
  a barrier around `TensorRTEngine.infer` (to force two inferences to overlap); a module finder that hides
  `tensorrt` or `cuda` in a subprocess (to prove the server refuses to start rather than falling back); and
  one deliberately invalid `cudaMemcpy` (to prove a failed CUDA call is reported and cleared).

Everything else about the embedder and the reranker is the real engine on the real GPU. A test that needs
vectors uses the `tensorrt_embedder` fixture; a test that mocks the repository takes `embedding_spy`.

Real vectors are not equal for equal meaning, so tests that depend on similarity use texts that are clearly
similar or clearly unrelated instead of identical vectors. The texts are in `tests/embedding_texts.py`; the
cosine values below were measured with the production embedder, and
`tests/integration/test_embedding_texts.py` pins them (tolerance 0.03), so a model or numerics change fails
there first.

| Pair | Cosine | Relied on by |
|---|---|---|
| Sourdough feeding notes, other number in the title | 0.99 | duplicates above the 0.89 obsolete-warning threshold |
| Sourdough feeding and sourdough baking | 0.83 | links above the 0.7 auto-link cutoff, no obsolete warning |
| Sourdough feeding and Postgres pool sizing | 0.46 | unrelated, below the cutoff |
| Sourdough baking and Postgres pool sizing | 0.37 | unrelated, below the cutoff |
| Feeding query and the feeding notes, the baking note | 0.88, 0.78 | the query finds the feeding notes first |
| Backup seeds "Original memory/content 0" and "1", "2" | 0.946, 0.932 | the obsolete warning fires in the backup-restore checks |
| Backup seed and the same text with the "migrated: " prefix | 0.933 | the changed-provider embedder differs from the original |
| "Alice private secret" and "Bob own note" memories | 0.77 | cross-user reference checks link above the cutoff, asserted before the test |

The embedder tests (`tests/integration/test_tensorrt_embedder.py`) compare vectors with goldens computed
once from the CPU fp32 model, check unit length, batching and chunking at 7, 8, 9 and 21 texts (the default largest batch is 8), that the results are equal between largest batches (embedder 1, 8 and 16, reranker 10, 20 and 32, in `tests/integration/test_tensorrt_batch_sizes.py`),
truncation at 512 tokens, concurrency and cancellation, and that the embedder and the reranker report the same
CUDA context. `tests/e2e/test_standalone_e2e.py` starts the real server in a subprocess with a
static token, no `GATEWAY_*` variable, `HF_HUB_OFFLINE=1` and a guard that refuses and records every
connection that is not loopback (the test's own Qdrant node is on loopback), then runs create, auto-link, a reranked query, link and mark-obsolete; it
fails if the guard recorded anything.

### Qdrant for the tests

Memories live in Qdrant, so the suites need a real server (version 1.20.0 or newer; the tests pin `qdrant/qdrant:v1.20.3`).
`tests/qdrant_support.py` starts it through Docker on a random loopback port with an API key, once per pytest process, and
removes the container at the end. The preflight pulls the image (`qdrant/qdrant:v1.20.3`) when it is not local; a run that
cannot start it (no Docker, an unreachable registry) ends with exit code 2 and the cause, it never skips. `AXIMEM_TEST_QDRANT_URL` (with `AXIMEM_TEST_QDRANT_API_KEY`) points the suites at
a single-node server that already runs instead, such as one you started yourself, which may also hold other collections: the tests then
work in collections under a prefix of their own (`tests/qdrant_guard.py` refuses any other and removes the leftovers of killed runs) and
delete them afterwards. The quality gates read the two settings from the environment or the git-ignored `.env`, use both or neither
and fail when only one is set (see
[Qdrant requirement](quality-gates.md#pipeline)).

Tests share the node's collections and stay apart by tenant: the `qdrant_env` fixture gives every test a tenant namespace of
its own, so the same tenant name ("alice", `DEFAULT_TENANT`) is a different tenant in every test. A test that needs collections
of its own (re-embedding, snapshots, the layout, anything that counts all memories or switches the live generation) uses
`isolated_qdrant` or `isolated_stack`. Creating the collections costs about 5 seconds (eight payload indexes), which is why the
shared ones exist; keep the isolated tests few.

### Integration Tests

**Location**: `tests/integration/`

**Purpose**: Test business logic and the Qdrant repository on a real node (the embedder and the reranker are real; only HTTP I/O
is stubbed)

**Run locally**:
```bash
uv run pytest tests/integration/
```

These tests run the production repository on real Qdrant and the real embedder and reranker, and form the bulk of our test
suite. Four modules protect the storage design and are worth reading first:

- `test_tenant_chokepoint.py`: every `MemoryRepository` method is run behind a recording Qdrant client, and every read must carry
  the acting tenant's condition, every query must be by vector, and every write must stamp the tenant or select by it. A new
  protocol method fails the test until it has a scenario. The detector is tested against a repository that forgets the tenant.
- `test_qdrant_cas.py`: overlapping writers never lose one another's change, a toggle several writers race for has one winner, and a
  write whose answer is lost takes effect once, a write that was overtaken is still counted as applied (and one overtaken beyond
  the claim history reports an unknown outcome), and an edit that straddles a re-embedding switch is made again on the new
  generation. The detector is tested against a check-then-write updater that must be reported as losing changes.
- `test_qdrant_read_consistency.py`: the reads that decide a write or copy data away ask a majority of the replicas, and replicas that disagree about a memory are awaited, then answered with a conflict (never "missing"); the same goes for the read-back of a write, which is neither replayed nor reported lost because the replicas disagree about the point it wrote.
- `test_qdrant_store.py`: the scopes, create-if-absent, the guarded writes and the read-back of claim tokens.
- `test_qdrant_schema.py` and `test_qdrant_pool.py`: the collection layout and embedder checks that stop a start, the generations
  and the live alias, the failover between nodes and the retry of ambiguous failures. `test_qdrant_links_rebuild.py` stops the move
  of the links collection to a new layout at each of its steps (`tests/relayout_support.py` leaves the node at the two that matter), finishes it, and
  checks that nothing starts or copies the links away while they wait in the staging collection.

### End-to-End Tests

#### Single-node E2E Tests

**Location**: `tests/e2e/`

**Purpose**: Test the complete stack (REST, MCP, CLI, authentication, the real server in a subprocess) on a real Qdrant node

**Requirements**: an NVIDIA GPU (see above) and Docker for the Qdrant node

**Run locally**:
```bash
uv run pytest tests/e2e/
```

**CI Status**: Not run on hosted runners (they have no GPU). Runs in the `pre-push` hook on your machine, as part of the
`tests` gate, and on the maintainer's self-hosted GPU runner (`gpu-ci.yml`) for pull requests from branches of this repository.

The suite is large (several thousand tests across the integration and e2e directories), so run a single file or `-k` selection
while iterating and the whole directory before pushing.

#### Cluster E2E Tests

**Location**: `tests/cluster/` (marker `cluster`; the default `pytest` options exclude them with `-m "not cluster"`)

**Purpose**: Test the concurrency design on a real three-node Qdrant cluster: replication factor 3, write consistency factor 2,
strong write ordering, an API key, internal authentication between the nodes. The backup and restore round trip also runs
with replication factors 2 and 1, where a node's snapshot holds only some of the shards

**Run locally**:
```bash
uv run pytest tests/cluster -m cluster
```

The fixtures start the three containers and a network, wait for the cluster to form, and remove everything at the end. The
`e2e-qdrant` gate runs this suite and writes its coverage to a data file of its own that `coverage` combines with the one of `tests`, so the `coverage` gate cannot pass on a machine without Docker if
code only the cluster run reaches is left untested.

#### Backup and recovery tests

These tests use the real Qdrant node. They check that a snapshot backup restores memories, metadata, links, obsolete state and
searchable vectors, that an export imports into an empty instance and can be imported twice, and that `aximem-admin re-embed` leaves the
live generation untouched when the embedding provider fails after a saved batch or during the final search check.

The embedding provider is the real TensorRT embedder; a wrapper around it makes the provider fail on cue in the child process.

```bash
uv run pytest tests/e2e/test_backup_restore_e2e.py -q --durations=5
```

A push to a branch with an open PR starts both a push run and a PR run; newer runs cancel older runs for the same workflow and ref.

---
## Linting
linting with the pinned ruff (the `ruff` gate runs the same check)
```bash
uv run python -m scripts.quality gate ruff
```

## CI/CD Workflows

### `ci.yml` - Continuous Integration

**Triggers**: Every push and pull request

**Purpose**: Fast feedback for contributors, on hosted runners only. The workflows have no GPU and no Docker, so they run
only the checks that need neither; the rest runs in the `pre-push` hook (see
[quality-gates.md](quality-gates.md#where-the-gates-run)).

**Matrix**: Python 3.14.

**Jobs**:
1. `lint` (hosted Ubuntu runner): the `architecture` gate (boundaries, rule proofs and the rules of the workflow files,
   `tests/architecture/`), then the `ruff` gate. The TensorRT libraries are left out of its environment
   (`--no-install-package tensorrt-cu13-libs`).
2. `smoke-test` (hosted runner, after `lint`): the `package` gate, then the `wheel` gate: it builds the wheel, installs
   the locked dependencies without the TensorRT libraries and the wheel on top, checks that `aximem --help` works, and
   resolves the wheel's metadata with the NVIDIA index that the README documents for pip and `uv tool install` (the
   three TensorRT packages must come from that index).

A push to a branch with an open pull request starts a push run and a pull request run; a newer run cancels an older one
of the same workflow and ref. The Windows leg was removed because the TensorRT reranker is Linux-only.

**Merge requirements**: Configure branch rules to require this workflow's `lint` check (the one that runs the architecture
tests). The workflow alone does not make it mandatory for merging. CI does not run the tests: they are proven by the
`pre-push` hook of whoever pushes.

### `quality.yml` - Quality Gates

**Triggers**: Every push and pull request, and manual dispatch

**Purpose**: Run the static gates of the local Git hooks (`scripts/quality`) under the same gate names, so a bypassed hook
is caught

**Jobs**: `static` (lint, import boundaries, security, shell scripts and workflows, dead code, complexity, types and pylint, on Python 3.14) and `trivy`
(the pinned release binary, checked against its SHA-256, after the `vex` and `malware` gates). Snapshots, coverage, memory budgets, Qodana and mutation are not
here: they need the GPU, Docker or a token and run in the `pre-push` hook. See [quality-gates.md](quality-gates.md).

### `codeql.yml` - CodeQL

**Triggers**: A push to `main`, and a pull request into `main`

**Purpose**: Analyse the Python code and the workflow files of the repository with GitHub's CodeQL on a hosted runner (job
`analyze`, once for the language `python` and once for `actions`, without a build) and report the alerts to code scanning.
It is a report for the maintainer, not one of the quality gates: it has no local equivalent, no entry in
`scripts/quality/registry.py` and no hook runs it. A failed run of the push to `main` does block a release, as the entry
for `scorecard.yml` below says.

### `scorecard.yml` - OpenSSF Scorecard

**Triggers**: A push to `main`, and manual dispatch

**Purpose**: Publish the [OpenSSF Scorecard](https://scorecard.dev/viewer/?uri=github.com/Axiumine/aximem) result of the
default branch, which the badge in the README reads. It runs on a hosted runner with a read-only token (the Scorecard job
alone may write the code scanning results and request the OIDC token that signs the result) and holds no secret. It
publishes a result for readers and is not a quality gate, but it is not free of consequence: `scripts/release/ci_green.py`
requires every push-triggered run of `main` on the merge commit of the release (the commit the tag is made on) to be non-failed, so a failed run of this workflow (the
API refused the result, or Scorecard was unreachable) or of `codeql.yml` stops a release until the run is repeated
(`gh run rerun`). A run that the `if` of the job skipped counts as skipped, not as failed.

### `publish.yml` - PyPI Publication

**Triggers**: `workflow_dispatch` on a release tag `v<version>`, which `scripts/release-pypi.sh` starts after its guard; a
GitHub release made by hand starts nothing

**Purpose**: Verify the files that `release.yml` signed (digests, cosign identity, the release guard, `dist-check`), then,
after the reviewers of the environment `pypi` approve, publish them to PyPI by trusted publishing. It builds nothing and
holds no token.

### `publish-testpypi.yml` - TestPyPI Rehearsal

**Triggers**: `workflow_dispatch` on a release tag `v<version>`, which `scripts/release-testpypi.sh` starts after its guard; no
other workflow and no script starts it

**Purpose**: The advisory rehearsal of `publish.yml`: the same verification of the signed files, then, after the reviewers of
the environment `testpypi` approve, an upload to `https://test.pypi.org/legacy/` by trusted publishing. It is `publish.yml`
with a closed table of differences (`tests/architecture/test_publish_testpypi_workflow.py` builds the one from the other), builds
nothing, holds no token and is not a gate: nothing on the PyPI path reads it.

---

## Creating a Release

There is one route, and it is a script: `scripts/release-pypi.sh <version>` builds the version, commits the changelog stamp
and the digest manifest, and carries that commit to `main` in a pull request (a branch `release/<version>`, the required
checks, a merge commit made by GitHub), then tags the merge commit, waits for the signing, dispatches `publish.yml` and
checks what PyPI serves. Nothing is pushed to `main`: the rules for `main` refuse a direct push from anyone, the maintainer
included, and the script has no flag that would push there. Do not tag by hand and do not publish a GitHub release by hand: a
hand-made release publishes nothing, and a tag pushed by hand starts `release.yml` without the release commit and the manifest
that it needs. The setup, the steps and what to do when one stops are in [Releasing Aximem](release.md). Before the real upload,
`scripts/release-testpypi.sh <version>` rehearses the same signed files on TestPyPI; it is optional and advisory, makes no
release, and is described there too. Once a version is on an index, `scripts/smoke-release.sh --index testpypi|pypi <version>`
installs its files from there and uses the server they start, on this machine's GPU, Docker and models; it is advisory too.
What happens when the lead maintainer cannot release (nobody is named to take over) is in
[GOVERNANCE.md](../GOVERNANCE.md#if-the-lead-is-unavailable).
