# Releasing Aximem

A release is one tag, `v<version>`, on `main`. The tag starts [release.yml](../.github/workflows/release.yml), the only workflow
of the repository, and everything that is published is built there. No PyPI token or password exists: PyPI takes the upload
from that workflow by trusted publishing.

## What the workflow does

The jobs run one after the other, and the first failure stops the run.

| Job | What it does |
|---|---|
| `checks` | on a tag, requires the section `## [v<version>]` of `CHANGELOG.md` first; then `stage release` ([quality gates](quality-gates.md)) |
| `build` | `uv build` (the version comes from the tag), checks the file names and that the package holds only the source |
| `github-release` | GitHub release with that changelog section as its notes, the wheel and the sdist, and a build provenance attestation |
| `publish` | uploads the two files to PyPI, after the reviewers of the environment `pypi` approve |

No job has a GPU or Docker, so **no integration or end-to-end suite runs before a release**. Run
`uv run python -m scripts.quality gate tests` on a GPU machine before tagging.

## Once, before the first release

* On PyPI, add a pending publisher (Your projects, Publishing): project `aximem`, owner `Axiumine`, repository `aximem`,
  workflow `release.yml`, environment `pypi`.
* On GitHub: the environment `pypi` has required reviewers and accepts the tags `v*.*.*` only. A tag ruleset on `v*` forbids
  deleting or moving a tag. `main` is the default branch (a run started by hand needs the workflow there).

## Release

A tag is never deleted or moved, so **do the dry run first**: it runs `checks` and `build` and publishes nothing.

```bash
gh workflow run release.yml --ref main
gh run watch
```

Then, with `gh auth login` done, from a clean checkout of the remote `main`:

```bash
./scripts/release.sh prepare X.Y.Z   # release/X.Y.Z: stamps CHANGELOG.md, pushes, opens the pull request into main
# merge the pull request, then update the checkout:
git fetch axiumine && git switch --detach axiumine/main
./scripts/release.sh tag X.Y.Z       # annotated tag on main, pushed alone; this starts the release
gh run watch                         # and approve the environment pypi when asked
```

The remote is `axiumine`; set `RELEASE_REMOTE` for another name ([scripts/lib/project.sh](../scripts/lib/project.sh)). Both
pushes run the `pre-push` hook.

## When it fails

* **In `checks` or `build`:** nothing is published, but the tag exists and stays. Fix on `main` and release the next version.
* **In `github-release` or `publish`, for a reason outside the code:** `gh run rerun <run-id> --failed`. If a half-made GitHub
  release is left, delete the release (not the tag) first.
* **PyPI holds one of the two files:** PyPI never takes a file name twice. Release the next version.

## Checking a release

```bash
gh attestation verify aximem-X.Y.Z-py3-none-any.whl --repo Axiumine/aximem
```

The files on PyPI also carry a PEP 740 attestation that names `release.yml`.
