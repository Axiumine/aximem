# Releasing Aximem

A release is one tag, `v<version>`, on `main`. The tag starts [release.yml](../.github/workflows/release.yml), the only workflow
of the repository, and everything that is published is built there. No PyPI token or password exists: PyPI takes the upload
from that workflow by trusted publishing.

## What runs where

Everything that checks the code runs before the tag or in the workflow, **strictly one step after the other, and the first
failure stops everything after it**: a later job never starts when an earlier one failed.

| Step | Where | What it does |
|---|---|---|
| `scripts/release.sh tag` | your machine, before any tag exists | `gate qodana`, then `gate e2e-qdrant` (the three-node cluster suite). Both need Docker, and Qodana a token from the secrets manager, which no job of the workflow can have. If one fails, no tag is made |
| `checks` | hosted runner | on a tag, requires the section `## [v<version>]` of `CHANGELOG.md` first; then `stage release` ([quality gates](quality-gates.md)) |
| `gpu-tests` | self-hosted GPU runner | the runner preflight, `uv sync`, a Qdrant node of its own, then `gate tests`, `gate coverage` and `gate memray`, one at a time. At most 240 minutes |
| `gpu-mutation` | self-hosted GPU runner | the same preflight, install and node, then `gate mutation` on the functions of `app/` changed since the previous release tag. At most 300 minutes |
| `build` | hosted runner | `uv build` (the version comes from the tag), checks the file names and that the package holds only the source |
| `github-release` | hosted runner | GitHub release with that changelog section as its notes, the wheel and the sdist, and a build provenance attestation |
| `publish` | hosted runner | uploads the two files to PyPI, after the reviewers of the environment `pypi` approve |

The self-hosted jobs run on the owner's GPU PC ([ci-runner.md](ci-runner.md)) and start only for a pushed tag or for a run of
`main` started by hand, never for a pull request. Their base for mutation is the release tag before the one being built (a dry
run: the latest release tag); with no earlier release tag, the gate keeps its own base and reports `SKIP`.

### Before you tag: free the GPU

The two GPU jobs load the real TensorRT models and share one card with the live Aximem service and the worker LLM services
([GPU sharing](ci-runner.md#gpu-sharing)). The preflight needs 6 GiB free and waits ten minutes for it, then fails the job.
**Stop the worker model services on that PC before you tag, and leave them stopped until `gpu-mutation` is done**: the run takes
hours, and a service that starts in the middle can make a mutant fail for lack of memory.

### What the dry run does not cover

The dry run (below) runs `checks`, `gpu-tests`, `gpu-mutation` and `build` on `main`, and publishes nothing. It does **not**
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

A tag is never deleted or moved, so **do the dry run first**: it runs `checks`, the two GPU jobs and `build`, and publishes
nothing (stop the worker model services first).

```bash
gh workflow run release.yml --ref main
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
* **In `checks`, `gpu-tests`, `gpu-mutation` or `build`:** nothing is published, but the tag exists and stays. Fix on `main` and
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
