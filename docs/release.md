# Releasing Aximem

A release is one tag, `v<version>`, on `main`. The tag starts [release.yml](../.github/workflows/release.yml), the release
workflow of the repository, and everything that is published is built there. No PyPI token or password exists: PyPI takes the upload
from that workflow by trusted publishing.

## What runs where

Everything that checks the code runs before the tag or in the workflow, **strictly one step after the other, and the first
failure stops everything after it**: a later job never starts when an earlier one failed.

| Step | Where | What it does |
|---|---|---|
| `scripts/release.sh tag` | your machine, before any tag exists | `gate qodana`, then `gate e2e-qdrant` (the three-node cluster suite). Both need Docker, and Qodana a token from the secrets manager, which no job of the workflow can have. If one fails, no tag is made |
| `checks` | hosted runner | on a tag, requires the section `## [v<version>]` of `CHANGELOG.md` first; then `stage release` ([quality gates](quality-gates.md)) |
| `gpu-tests` | self-hosted GPU runner | the runner preflight, `uv sync`, a Qdrant node of its own, then `gate tests`, `gate coverage` and `gate memray`, one at a time. At most 240 minutes |
| `gpu-model-matrix` | self-hosted GPU runner | the same preflight, install and node, then `gate model-matrix` (every supported embedder and reranker against its CPU reference), **only when a file of the models changed since the previous release tag**: otherwise the gate reports `SKIP` and the job passes. At most 240 minutes |
| `gpu-mutation` | self-hosted GPU runner | the same preflight, install and node, then `gate mutation` on the functions of `app/` changed since the previous release tag. At most 300 minutes |
| `build` | hosted runner | `uv build` (the version comes from the tag), checks the file names and that the package holds only the source |
| `github-release` | hosted runner | GitHub release with that changelog section as its notes, the wheel and the sdist, and a build provenance attestation |
| `publish` | hosted runner | uploads the two files to PyPI, after the reviewers of the environment `pypi` approve |

The self-hosted jobs run on the owner's GPU PC ([ci-runner.md](ci-runner.md)) and start only for a pushed tag or for a run of
`main` started by hand, never for a pull request. Their base is the release tag before the one being built (a dry run: the latest
release tag), named by the same script for both jobs (`scripts/release/previous-release.sh`): `gpu-mutation` mutates the functions
of `app/` changed since it (`MUTATION_BASE`), and with no earlier release tag its gate keeps its own base and reports `SKIP`.
`gpu-model-matrix` runs the model matrix only when `git diff --name-only <base> HEAD` (`MODEL_MATRIX_BASE`) touches one of the
files the models depend on (`MATRIX_INPUTS` in `scripts/quality/model_matrix.py`: the embeddings adapters, the model settings,
the matrix tests and fixtures, `pyproject.toml`, `uv.lock`); with no earlier release tag it runs. The job is never left out by a
condition, because a job that is left out leaves out every job after it: the gate decides, and `SKIP` is a pass.

The matrix is slow. A run that does run it downloads the model files from Hugging Face the first time and builds an engine for
every model, the first time and again after a TensorRT or model change; both stay in the cache of the runner
([ci-runner.md](ci-runner.md#the-model-matrix-job)). A release that changes no model skips it.

### Before you tag: free the GPU

The three GPU jobs load the real TensorRT models and share one card with the live Aximem service and the worker LLM services
([GPU sharing](ci-runner.md#gpu-sharing)). The preflight needs 6 GiB free and waits ten minutes for it, then fails the job.
**Stop the worker model services on that PC before you tag, and leave them stopped until `gpu-mutation` is done**: the run takes
hours, and a service that starts in the middle can make a model test or a mutant fail for lack of memory.

### What the dry run does not cover

The dry run (below) runs `checks`, `gpu-tests`, `gpu-model-matrix`, `gpu-mutation` and `build` on `main`, and publishes nothing.
Its model matrix runs only if the models changed since the latest release tag, so a dry run on a `main` that changed no model
since then reports `SKIP` there. To prove the job once without a model change, start the run with the input `model_matrix`:

```bash
gh workflow run release.yml --ref main -f model_matrix=true
```

The input is a switch of the run by hand (`MODEL_MATRIX_FORCE=1` for the gate); a pushed tag has no inputs and never forces it. It
does **not**
run `qodana` or `e2e-qdrant`: they run only in `scripts/release.sh tag`. Started by hand on another branch, the workflow runs
`checks` only: the GPU jobs and everything after them are left out.

## Once, before the first release

* On PyPI, add a pending publisher (Your projects, Publishing): project `aximem`, owner `Axiumine`, repository `aximem`,
  workflow `release.yml`, environment `pypi`.
* On GitHub: the environment `pypi` has required reviewers and accepts the tags `v*.*.*` only. A tag ruleset on `v*` forbids
  deleting or moving a tag. `main` is the default branch (a run started by hand needs the workflow there).
* The self-hosted runner `pcgio-gpu` is installed, online and idle ([ci-runner.md](ci-runner.md#installing)). With it offline a
  GPU job waits in the queue, and so does the rest of the release; with it busy with another job, the job waits its turn.

## Release

A tag is never deleted or moved, so **do the dry run first**: it runs `checks`, the three GPU jobs and `build`, and publishes
nothing (stop the worker model services first). When the release changes a model, the dry run with `-f model_matrix=true`
is the one that proves the matrix job on the runner.

```bash
gh workflow run release.yml --ref main                       # the model matrix runs only if a model changed since the last release
gh workflow run release.yml --ref main -f model_matrix=true  # or whatever changed: proves the job on the runner
gh run watch
```

Then, with `gh auth login` done, from a clean checkout of the remote `main`:

```bash
./scripts/release.sh prepare X.Y.Z   # release/X.Y.Z: stamps CHANGELOG.md, pushes, opens the pull request into main
# merge the pull request, then update the checkout:
git fetch axiumine && git switch --detach axiumine/main
./scripts/release.sh tag X.Y.Z       # qodana, then e2e-qdrant; then the annotated tag on main, pushed alone: this starts the release
gh run watch                         # and approve the environment pypi when asked
```

The remote is `axiumine`; set `RELEASE_REMOTE` for another name ([scripts/lib/project.sh](../scripts/lib/project.sh)). Both
pushes run the `pre-push` hook. `tag` needs Docker and the Qodana token (from Infisical, else the environment or `.env`;
[quality gates](quality-gates.md#secrets)) for its two gates, which run on the checkout before the tag.

## When it fails

* **In `qodana` or `e2e-qdrant` of `release.sh tag`:** no tag was made. Fix on `main`, merge, and run `tag` again.
* **In `checks`, `gpu-tests`, `gpu-model-matrix`, `gpu-mutation` or `build`:** nothing is published, but the tag exists and stays. Fix on `main` and
  release the next version. A job that failed only because the GPU was busy (the preflight says so) is not a code failure:
  free the GPU and `gh run rerun <run-id> --failed`.
* **In `github-release` or `publish`, for a reason outside the code:** `gh run rerun <run-id> --failed`. If a half-made GitHub
  release is left, delete the release (not the tag) first.
* **PyPI holds one of the two files:** PyPI never takes a file name twice. Release the next version.

## Checking a release

```bash
gh attestation verify aximem-X.Y.Z-py3-none-any.whl --repo Axiumine/aximem
```

The files on PyPI also carry a PEP 740 attestation that names `release.yml`.
