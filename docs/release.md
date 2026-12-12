# Releasing Aximem

Aximem ships to one place, PyPI, by trusted publishing. A version is one tag, `v<version>`, and a tag is cut on `main` only, after
the maintainer promoted `dev` to `staging` and `staging` to `main` (work lands on `dev`; see [AGENTS.md](../AGENTS.md#branches)). The route is:

1. `scripts/release-pypi.sh <version>` on the maintainer's machine builds the version, makes the release commit, carries it
   to `main` in a pull request that GitHub merges with a merge commit once the required checks are green, and tags the merge
   commit (nothing is pushed to `main`: the rules for `main` refuse a direct push from anyone);
2. the tag starts `.github/workflows/release.yml`, which rebuilds the package, signs the files (cosign, keyless) and attests
   them (SLSA-3) and uploads nothing;
3. once the signing succeeded and the guard is satisfied, the script dispatches `.github/workflows/publish.yml` on the tag;
4. its job `verify` proves the signed files again; the reviewers of the environment `pypi` approve; its job `publish`
   uploads them to PyPI with an OIDC identity, and the script reads PyPI until it serves the manifest's bytes.

No PyPI token, password or environment file exists anywhere in this flow, and `uv publish` is never run. What the script
does use is the maintainer's own GitHub login, which it neither reads nor stores: `gh auth login` (see "Once, before the
first release") for the GitHub API, the pull request, the CI runs, the release downloads and the dispatch, and the same login in
git for the push of the release branch and of the tag. PyPI is only read, without any login. A GitHub release made by hand starts nothing:
`publish.yml` runs only when it is dispatched on a tag. What happens when the lead maintainer cannot release is in
[GOVERNANCE.md](../GOVERNANCE.md#if-the-lead-is-unavailable): nobody is named to take over, and the lead is the only owner of
the PyPI project and the only required reviewer of the release environments.

Before the real upload the same signed bytes can be rehearsed on TestPyPI, with `scripts/release-testpypi.sh <version>` and
`.github/workflows/publish-testpypi.yml` (see "Rehearsal on TestPyPI"). TestPyPI is not a second place to ship to: the
rehearsal is advisory, not a gate, nothing on the PyPI path reads it, and it never touches PyPI. Once a version is on an index,
`scripts/smoke-release.sh` installs its files from there and uses the server they start (see "Install check of a release").

## What the release guarantees

PyPI refuses a second upload of a file name for good, even after the file is deleted. So the dispatch is the last step, and
a version reaches PyPI only when its exact release commit is merged into `main`, green in CI, tagged and signed, and the files
being uploaded are byte for byte the files that were signed. The proof is in code, in `scripts/release/guard.py`, and holds
five conditions before the workflow is dispatched (and again inside `publish.yml`). "That commit" below is the commit the tag
points at, which is the merge commit of the release pull request (see "What the tag points at"):

1. that commit is on the remote's `main`, and the manifest `release-digests.json` on disk is the one committed there;
2. every push-triggered CI run of `main` on that commit is completed, and green;
3. the tag is on the remote and points at that commit;
4. the `release.yml` run that the push of the tag started succeeded, and the GitHub release carries a whole `.sigstore.json`
   bundle for every file of the manifest, each signing that file's sha256;
5. the files that will be published, the signed ones downloaded from the GitHub release, are byte-identical to the
   manifest's digests and are the only files there.

A fixed HIGH or CRITICAL finding of the dependency scan stops a release, at the CI check of the second condition and at the
preflight gate of "Cutting a release"; [Dependency findings](quality-gates.md#dependency-findings) says which findings block,
and what the maintainer checks by hand before a release.

### What the tag points at

The tag `v<version>` points at the merge commit M of the release pull request, not at the release commit R that the script
made (R is M's second parent, so it is reachable from the tag and from `main`). Everything that reads the tag was checked
before this was decided:

* The guard (conditions 2 and 3, here and in `publish.yml`, which is frozen per tag) asks for the push-triggered CI runs of
  `main` on the tagged commit. R was a branch and a pull request head, so the runs it has are those of the branch
  `release/<version>` and of the pull request, none of them a run of `main`; M is the commit that `main` was moved to, and
  CI ran on it there. A tag on R would need a different condition 2 (the runs of the pull request in place of the runs of
  `main`), which loosens the one check that ties the tag to the CI of `main`. On M the guard is unchanged.
* The tree of M is the tree of R. The rules for `main` want the pull request up to date with `main`, the script refuses a
  release commit whose base is behind, and `python3 -m scripts.release.pull_request merge-commit` compares the two trees and
  refuses a merge commit that differs. So `release-digests.json` committed at the tag is the manifest the build wrote.
* `release.yml` rebuilds from the tagged tree, at the epoch and the version that the manifest records, and signs only if
  the rebuild is byte-identical to the manifest. The epoch is the commit time of the commit before R, written in the manifest,
  so it does not depend on which commit is tagged. The SLSA provenance names the tag and the commit M. The integrity check
  and `publish.yml` read the manifest at the tag (`git show`), and M holds the same file as R.
* A squash or a rebase of the pull request gives its commit another hash and no merge commit has R as a parent: the script
  stops without a tag (the version is not spent) and says so. Only a merge commit is accepted.

The checks that ran on R, as the head of the pull request, are the ones the rules for `main` require (see "Cutting a
release", step 8); the checks on M are the push runs of `main`. Both are green before the tag exists.

`release.yml` rebuilds the package from the tag at the epoch and the version that the manifest records, refuses to sign
unless the rebuild is byte-identical to the manifest, checks that the package holds only Aximem's source (the `dist-check` of
the [package gate](quality-gates.md#package-contents)), signs each file with cosign (keyless) and attests them with the
SLSA-3 generator. The GitHub release that the files are attached to gets the section `## [v<version>]` of `CHANGELOG.md` at
the tag, the one the script stamped from `## [Unreleased]`, as its notes, and the run stops before it builds anything when that
section is missing, repeated, empty or longer than the 125,000 characters that GitHub accepts as a release body
(`scripts/release/notes.py`). The build backend is pinned to exact versions in `pyproject.toml` (`[build-system]`), so that
the build on the maintainer's machine and the rebuild in CI agree (a test requires every entry to be an exact `==` pin). The dependencies
of the two packages are not pinned: should one of them change the bytes, the rebuild no longer equals the manifest and the
signing run refuses, after the tag is pushed; PyPI holds nothing then, and the next version is released.

### What protects the upload

PyPI trusts a workflow file and an environment name. It does not check the ref the workflow ran on, and a check written
inside `publish.yml` cannot protect the file itself. The controls that keep any other ref from publishing are the settings
of the repository:

* the environment `pypi` accepts deployments from selected tags that match `v*.*.*` only (not from every branch, not from
  the protected ones), has required reviewers, and does not let administrators bypass them;
* a tag ruleset on `v*` forbids creating the tag to anyone but the maintainer, and moving or deleting it; its bypass list
  may name repository admins only, and `publish-ready` refuses a ruleset that lets the Write role or anybody else bypass it;
* the guard in CI (the job `verify` of `publish.yml`) is defence in depth: it checks the same five conditions on the files
  the reviewers are asked to approve.

`python3 -m scripts.release.guard publish-ready --repo Axiumine/aximem` checks all of these settings, and the release script
runs it every time before it does anything else.

### The tag of the SLSA generator

`release.yml` calls the SLSA generator by tag (`@v2.1.0`): its verifier needs a tag, so a commit pin is impossible, and a tag
can be moved. The workflow therefore records the commit the tag pointed to when it was chosen (`SLSA_GENERATOR_COMMIT`, next
to `SLSA_GENERATOR_VERSION`), and `publish-ready` reads what the tag points to on GitHub now, through the tag objects in
between, and refuses the release when it is another commit, naming both. The check cannot see a tag moved between the
check and the signing run, which starts minutes later. To move to another version, change the version, the tag in `uses:` and
the commit in one commit (the commit is `git ls-remote https://github.com/slsa-framework/slsa-github-generator refs/tags/<tag>`;
read the generator's release notes first); a test keeps the version and the tag in `uses:` together and requires the commit to be 40 hex digits.

## Once, before the first release

* Make `Axiumine/aximem` public first. `publish-ready` refuses a private repository, the guard in CI reads `main` without
  credentials, and the tag rule of the environment needs it. Check that `git ls-remote https://github.com/Axiumine/aximem`
  works without logging in.
* PyPI: an account with a hardware-key second factor, and no API token, ever. Check that
  <https://pypi.org/project/aximem/> answers 404 (the name is free). Right before the first release, add a pending publisher
  (Your projects, Publishing): project `aximem`, owner `Axiumine`, repository `aximem`, workflow `publish.yml`, environment
  `pypi`. The project is created by the first upload, which may fail; from the first dispatch on it is an ordinary publisher
  and a retry needs no setup.
* TestPyPI, only for the rehearsal (leave it out to release without one): an account on test.pypi.org, which is not the
  account of pypi.org, with a hardware-key second factor and no API token, ever. Check that
  <https://test.pypi.org/project/aximem/> answers 404. Right before the first rehearsal, add a pending publisher there (Your
  projects, Publishing): project `aximem`, owner `Axiumine`, repository `aximem`, workflow `publish-testpypi.yml`, environment
  `testpypi`. `publish-testpypi.yml` is registered on test.pypi.org only: never on pypi.org, where `publish.yml` is the one
  publisher. TestPyPI is a scratch index and may delete a project and its files; if it does, add the pending publisher again.
* GitHub, Settings, Environments, `pypi`: Deployment branches and tags set to Selected, with one rule of the type tag,
  `v*.*.*`, and no branch rule; Required reviewers set, naming every maintainer who may approve a release (today the
  lead maintainer only); Allow administrators to bypass off; no secrets. Turn Prevent self-review on only when a second
  reviewer account exists: with one maintainer who approves their own deployment the gate is a pause, not a second pair of
  eyes. `publish-ready` enforces everything here except self-review.
* GitHub, Settings, Environments, `testpypi`, for the rehearsal: the same settings as `pypi` (Selected, one rule of the type
  tag `v*.*.*`, Required reviewers, Allow administrators to bypass off, no secrets).
  `python3 -m scripts.release.guard testpypi-ready --repo Axiumine/aximem` runs every check of `publish-ready` for it (the
  workflow `publish-testpypi.yml` active, the environment, the tag ruleset, the SLSA generator tag), and the rehearsal script
  runs it before it reads or dispatches anything.
* GitHub, Settings, Rules, Rulesets:
  * a tag ruleset on `refs/tags/v*`: creation restricted to the maintainer (the Admin role is the only bypass actor; it
    includes the `@vivi7` account, which is not a maintainer), update, deletion and non-fast-forward blocked
    (`publish-ready` enforces it, bypass list included). This bypass stays, unlike the one on `main`: creation of a release tag is
    refused to everyone else, so it is what lets the maintainer make the tag;
  * recommended: a branch ruleset that blocks the creation of `refs/heads/v*`, so no branch can be named like a tag;
  * a ruleset on `main` with **no bypass actor**: no force push or deletion, signed commits, a pull request with no
    required approval and no code-owner requirement (the one maintainer cannot approve their own pull request, so a required
    approval would stop every release), resolved conversations, merge commits allowed, and the required status checks
    (`lint (py3.14)`, `static (3.14)`, `trivy`, `smoke-test`, `analyze (python)`, `analyze (actions)`) in the strict form (the
    branch must be up to date with `main`). Nobody can push to `main`, the maintainer and the Admin role included: the
    release commit travels in a pull request, and no pull request merges before the checks are green. With no required
    approval nobody reviews the maintainer's own changes, release commits among them; that is an open item (see
    [GOVERNANCE.md](../GOVERNANCE.md#what-needs-a-hand-over)), not something the checks replace. `publish-ready` only warns
    when one of these rules is missing, and the release stops at the merge if the rules ask for more than the script can
    give (a required approval, for one).
* GitHub, Settings, General, Pull Requests: Allow merge commits on. The release merges its pull request with a merge
  commit and tags that commit, so `publish-ready` refuses a repository that has the option off, and warns when the
  pull request rule of `main` leaves merge commits out of its allowed methods. Squash and rebase may stay on for other
  pull requests; the release never uses them.
* GitHub, Settings, Actions, General: when Allow select actions is on, allow `actions/*`, `astral-sh/setup-uv`,
  `sigstore/cosign-installer`, `softprops/action-gh-release`, `pypa/gh-action-pypi-publish` and the workflow of the
  `slsa-framework` generator. The default workflow token may stay read-only.
* Install `uv`, `git`, `gh`, `curl`, `flock` and `timeout`, and Python 3.12 or newer as `python3`. The checks of
  `scripts/release/` use the standard library alone.
* Log in with `gh auth login` (github.com, HTTPS) with a fine-grained token limited to `Axiumine/aximem`: Contents, Pull
  requests, Actions and Workflows with write access, Administration with read access (`publish-ready` reads the environment
  and the rulesets, with their bypass lists; the release reads the rules in force on `main` and the check runs of the pull
  request). Run `publish-ready` once and adjust the token to what it reports. This login is the one credential a release
  needs: answer yes to "Authenticate Git with your GitHub credentials" (or run `gh auth setup-git`) so that git pushes the
  release branch and the tag to the HTTPS remote with it; an SSH remote is served by the maintainer's key instead. `publish-ready` is the first call a release makes to GitHub, so a missing or too narrow login stops it
  before anything is changed.
* Enable the hooks with `uv run python -m scripts.quality install`. A release makes a commit and pushes it to the release
  branch, and pushes the tag, so the pre-commit hook and the GPU gate of the pre-push hook run: a release needs the NVIDIA GPU
  and Docker like any other push.
  `SKIP` and `ONLY`, which leave gates out of a stage, make the script refuse to start.
* Sign commits in git (`commit.gpgsign`), with a key that is registered on the maintainer's GitHub account as a signing key.
  The rules for `main` require verified signatures, and a pull request merged with a merge commit carries the release commit
  onto `main` as it is. The script does not check the signature before it pushes, and it never rewrites a commit: an unsigned
  release commit is refused at the merge, and has to be dropped and made again (see "When it stops").
* The remote is `axiumine` (`RELEASE_REMOTE` in `scripts/lib/project.sh`, or the environment variable of that name),
  `https://github.com/Axiumine/aximem`. Check out the local branch that tracks `axiumine/main`, with HEAD equal to the pushed
  tip: the script refuses a branch that is behind, diverged or ahead of it. When the release is merged the script moves that
  branch on to the merge commit (a fast-forward), so that the pre-push gate of the tag tests the tree it pushes. The remote
  must already hold `release-superseded.json` (see below).
* Merge the release flow into `axiumine/main` before the first release: `workflow_dispatch` needs `publish.yml` (and
  `publish-testpypi.yml`, for the rehearsal) on the default branch and inside the tagged commit, and the pending publisher
  names that file. A release commit made before `publish-testpypi.yml` reached `main` cannot be rehearsed at its tag. Never push all tags to
  `axiumine` (`git push --tags`): the clone holds the tags of Forgetful (`v0.0.1` to `v0.5.5`, `models-v1.0.0`).
* After the first upload, check on PyPI (project, Publishing) that only `publish.yml` with the environment `pypi` is listed,
  and that no API token exists; after the first rehearsal, check the same on test.pypi.org (only `publish-testpypi.yml` with
  the environment `testpypi`). Then change the install notes that say the package is not on PyPI yet (`README.md`,
  `docs/`, `skills/aximem-*-setup`) in the commit that follows, and run the install check of each index
  (`scripts/smoke-release.sh --index testpypi <version>`, then `--index pypi`; see "Install check of a release").

### Rehearsal on TestPyPI

`scripts/release-testpypi.sh <version>` uploads the signed files of a release to TestPyPI, through
`.github/workflows/publish-testpypi.yml` in the environment `testpypi`, so that the trusted publisher, the environment and the
upload step are tried on a scratch index before the upload to PyPI that cannot be taken back. The files are the same bytes
that `publish.yml` will upload for the same tag: the signed files of the GitHub release, checked against the manifest by the
same guard, and by a job `verify` that is the one of `publish.yml` step for step (a test builds one from the other with a
closed table of differences).

The sequence is by hand, in two terminals of the same checkout, and the rehearsal needs no release of its own:

1. terminal A: `bash scripts/release-pypi.sh 0.6.0rc1`. It makes the release commit, merges it into `main` in a pull request,
   tags the merge commit, waits for the signing run and dispatches `publish.yml`, which waits for the approval of the
   environment `pypi`;
2. terminal B, once the release is tagged (the rehearsal waits for the signing run too): `bash scripts/release-testpypi.sh 0.6.0rc1`.
   The first line it prints says that it goes to TestPyPI, that it is advisory and that PyPI is not touched. It runs
   `testpypi-ready`, checks the signed files with the release guard and dispatches `publish-testpypi.yml` on the tag;
3. a reviewer approves the deployment to the environment `testpypi`. The rehearsal waits for the run, reads test.pypi.org until
   it lists both files with the manifest's digests, downloads them from `test-files.pythonhosted.org` and compares them, and
   prints the address of the `publish.yml` run that waits and `TestPyPI rehearsal complete: now approve environment pypi`;
4. only then approve the environment `pypi` for the run of terminal A. If the rehearsal failed, reject that deployment
   instead: the run fails and PyPI holds nothing.

Nothing enforces this order. The rehearsal is advisory, not a gate: the script does not know whether the deployment to `pypi`
was approved, and the PyPI path reads nothing of the rehearsal. The order is the maintainer's.

What the script does. It needs a release that `release-pypi.sh` made up to the signing run, with HEAD at the tree of the
release commit (the merge commit has the same tree); with none it stops and names `release-pypi.sh`. It finds the merge commit
of the release commit on `main`, which is the commit the tag is on. It makes no release: no commit, tag, push, build or changelog
stamp. It holds its own lock (`release-testpypi.lock`), so it runs beside the release, which holds `release-pypi.lock` while it
waits for the approval. It dispatches `publish-testpypi.yml` once on the tag (a live run is waited for, never a second one
dispatched), never `publish.yml`, and reads only `test.pypi.org` and `test-files.pythonhosted.org`, never `pypi.org` or
`files.pythonhosted.org`. The only ref it writes is the remote-tracking ref `refs/remotes/axiumine/main`, which the guard
fetches; HEAD, the branches and the tags are not changed. A re-run reads GitHub and TestPyPI first and continues from what
they hold: a version TestPyPI holds in full is verified with no dispatch, a half upload is finished by a dispatch.

What it proves, and what it does not. It proves that the signed bytes upload by trusted publishing from the workflow and the
environment and that TestPyPI serves them with the manifest's digests. It does not prove PyPI's own publisher, the
environment `pypi` or the project on pypi.org: those are registered apart and are first tried by the real upload, or by a
release candidate (below). A green rehearsal and a red first upload are possible. To look at a rehearsed file, download it from
`test-files.pythonhosted.org` and read the attestation on its page at test.pypi.org (its identity is `publish-testpypi.yml` at
the tag), and install the downloaded wheel by its path. Never install from TestPyPI by name, and never put TestPyPI on
`--extra-index-url`: a name on a scratch index that is not Aximem's would be taken for a dependency.
`scripts/smoke-release.sh --index testpypi <version>` does that install, and uses the server (see "Install check of a release").

| Stop of the rehearsal | What it means |
|---|---|
| the repository is not set up (`testpypi-ready`) | the reasons are listed and nothing was read or dispatched; fix the environment `testpypi`, the workflow or the rulesets named |
| no release commit of the version | run `release-pypi.sh <version>` first; the rehearsal never makes a release |
| HEAD is not the release commit's tree | check the release commit out, as for a re-run of the release; a fix on `main` cannot be rehearsed at this tag |
| the run waits for approval | a reviewer of the environment `testpypi` approves it; a re-run waits on the live run and never dispatches a second |
| the run is red or was cancelled | the tail of its log is printed and PyPI holds nothing; run the script again after the cause is fixed |
| TestPyPI refused a name already used, or holds the version with other bytes | the version is spent on TestPyPI only and is not rehearsed again (a refusal that only came from a lagging listing is the one case a later run can still finish); PyPI is unaffected, and the real release of that version is not spent. Rehearse the next version, or release without a rehearsal |
| TestPyPI does not list the files after a green run | its listing can lag; the script polls for 30 minutes from the green run, then stops. A re-run reads again, and may dispatch again, which leaves out the files TestPyPI lists |

Limits. TestPyPI may prune a project (it is a scratch index), and the first rehearsal creates the project from the pending
publisher: look at its Publishing page before each rehearsal. A defect in the TestPyPI code (the workflow, the script, the
guard commands) found once the release commit exists cannot be fixed in place: `rf_require_release_tree` requires HEAD to be
the release commit's tree, and `publish-testpypi.yml` is frozen per tag like `publish.yml`. Fix it on `main` and rehearse the
next version; the real release is not affected. So run `python3 -m scripts.release.guard testpypi-ready --repo Axiumine/aximem`
by hand before the real release, to see a refusal of the settings before any commit exists. The integrity check does not walk
TestPyPI, and a version on TestPyPI proves nothing about PyPI.

### Install check of a release

`scripts/smoke-release.sh [--keep] [--index testpypi|pypi] <version>` installs the files that an index serves for a version
and uses the server they start. It is run by hand, in the checkout that holds the tag, once for each index:

1. `--index testpypi` after the rehearsal has printed `TestPyPI rehearsal complete`, and before the environment `pypi` is
   approved: the files that are about to go to PyPI are installed from test.pypi.org first;
2. `--index pypi` after the release has printed `Release complete`: the files PyPI serves are installed and used the same way.

It needs the NVIDIA GPU, Docker and the models of Aximem, which is the machine of the pre-push gates (the server loads the real
TensorRT embedder and reranker), and the tag `v<version>` in the checkout (`git fetch` the tags first). It uploads nothing,
writes nothing in the repository and needs no credential: the only secrets are a random Qdrant key and a random bearer token,
made for the run and gone with it. It is advisory, not a gate: no hook, workflow or other script runs it or reads its result,
and the order is the maintainer's. It prints `ERROR: <reason>` and stops at the first thing that is not as it should be.

What it does, in order. It reads the digests of `release-digests.json` at the tag, which is signed, and trusts nothing the
index says; reads the JSON of the version on the index and requires it to list exactly the files of the manifest, each on the
files host of that index (`test-files.pythonhosted.org` or `files.pythonhosted.org`), over https only, with the manifest's
sha256; downloads them and compares the bytes. It installs the wheel by its path into a new Python 3.14 environment with
`https://pypi.nvidia.com` as the only extra index (TestPyPI is never an index of an install, and the shell's six index
variables of uv and pip, such as `UV_INDEX_URL` and `PIP_INDEX_URL`, are cleared), checks `uv pip check`, the version and
`aximem --help`. It starts a Qdrant container for the run (`qdrant/qdrant:v1.20.3`, a loopback port, a random key,
memory-backed storage, the label `aximem-wheelsmoke=1`) and `aximem-admin serve --transport http` from the new environment, on a
loopback port with static bearer-token authentication and a clean environment (none of the shell's `AXIMEM_*`, `QDRANT_*` or
proxy variables, no `.env`), and waits for `/health`. The installed command, as a client with the token, lists the tools, is
refused with a wrong token, saves four memories, finds the first by a paraphrase through the embedder and the reranker (with
a rerank score), reads it back and is told that an unknown id does not exist. The server is then stopped with SIGTERM and the
container removed, and so they are on any other end, an error or an interrupt: nothing is left but, with `--keep`, the
temporary directory with the files, the venv and the logs, whose path is printed. A run that was killed with SIGKILL can
leave a container: `docker ps -a --filter label=aximem-wheelsmoke=1` finds it. The last line is `<index> install and server
check passed: aximem <version>`.

What it proves, and what it does not. It proves that the index serves, byte for byte, the files that the signed tag records, and
that the wheel installs on this machine from today's dependencies, starts, authenticates and keeps and finds a memory with the
real models. It does not prove the signatures and the attestations (see "Checking a release"), the sdist (its bytes are compared,
it is never installed), the trusted publisher or the environment of the index (the rehearsal and the upload try those), the
dependencies of `uv.lock` (the install resolves afresh from pypi.org and pypi.nvidia.com, so a pass does not hold for another
day), or another Python, platform, GPU or configuration. Its tests (`test_release_smoke_script*.py`) run the real script with
fake `curl`, `uv`, `docker`, `nvidia-smi` and `aximem`, and need no GPU, Docker or network; the real thing is seen only by a run.

### Rehearsal with a release candidate

The first version goes up as a release candidate, because it settles what cannot be tried offline: the trusted publisher
(project, workflow `publish.yml`, environment `pypi`) and the settings that `publish-ready` reads, in the real service. The
rehearsal on TestPyPI settles most of the same on the scratch index, but not PyPI's own publisher, so the release candidate
stays the one real trial of that.
PyPI refuses a file name it has used, even for the same bytes, so a half-finished upload is not resumed by sending a file
twice: the job `publish` reads the project JSON and sends only the files that PyPI does not list.

1. Pick a version above the tags that came with the clone, for example `0.6.0`, and release `0.6.0rc1`:
   `bash scripts/release-pypi.sh 0.6.0rc1`. Approve the deployment when the script says it waits.
2. When it is green, dispatch the publish workflow a second time on the same tag:
   `gh workflow run publish.yml -R Axiumine/aximem --ref v0.6.0rc1 -f tag=v0.6.0rc1`.
3. A green second run, whose step `Leave out the files that PyPI already holds` names both files and whose step
   `Publish to PyPI` is skipped, proves that a finished upload is recognised and that nothing is sent twice. A red second
   run needs a look before `0.6.0` is released: `publish.yml` is frozen per tag, so a fix costs one more release candidate.
4. A release candidate whose run failed before PyPI took a file leaves a tag with nothing on PyPI. That is not an error:
   the next version releases normally, and the tag stays, because the rulesets forbid deleting it.

## Cutting a release

```bash
bash scripts/release-pypi.sh                # the last version on PyPI that is not yanked, nothing else happens
bash scripts/release-pypi.sh 0.6.0          # release 0.6.0
```

The version is `X.Y.Z`, with an optional `aN`, `bN`, `rcN`, `.postN` and `.devN` (`0.6.0`, `0.6.0rc1`), and nothing else.
It is written nowhere: the version of the package comes from the tag (hatch-vcs), and every build of the release pins it
with `SETUPTOOLS_SCM_PRETEND_VERSION`. The wheel and the sdist are `aximem-0.6.0-py3-none-any.whl` and `aximem-0.6.0.tar.gz`;
the script stops if the build makes anything else.

The steps, in order:

1. no argument: print the last version of `aximem` on PyPI that is not yanked, in PEP 440 order, and stop; a project that PyPI
   does not know yet has none. Otherwise the argument must be a version as above;
2. check the tools, the numeric waits, that `SKIP` and `ONLY` are unset, that no other release holds the lock
   (`release-pypi.lock` in the git directory), and that the remote is on github.com; then run `publish-ready`, which reads
   the settings of the repository and refuses a release that the settings would not protect. It changes nothing and runs
   every time;
3. fetch the remote, read the JSON of the project from `https://pypi.org/pypi/aximem/json`, and look in the history of HEAD for
   the release commit of this version (the manifest names the version and the tag `v<version>`). Found: a re-run (step 4).
   None: a new release (step 5). The state is read, never stored;
4. a re-run: the release commit must be merged into the remote's `main` already, or be the only commit ahead of it, and the
   manifest on disk the committed one. If PyPI holds every file of the manifest with its sha256, the script verifies the
   integrity, checks the downloaded copies, prints `Release complete` and stops. If PyPI holds none or some of the files, it
   continues at the carry to `main` (step 8). If PyPI holds other bytes, the version is spent and it stops;
5. a new release: the branch tracks `axiumine/main` and is in sync, the tracked tree is clean, the version is absent from PyPI
   (otherwise it is spent), the tag `v<version>` is free locally and on the remote and no remote branch has that name, no
   remote branch `release/<version>` exists (one is what an earlier attempt left), the
   **release integrity** of PyPI holds (every version on it has a pushed tag, a manifest that lists its files and a signed
   release, or is named in `release-superseded.json`; the version in hand may hold a subset of its manifest), and CI is green
   on HEAD. A refusal changes nothing;
6. the preflight gate, `python -m scripts.quality stage ci`; stamp the changelog (`## [Unreleased]` becomes
   `## [v0.6.0] - <date>`, with a new empty Unreleased above it); pin the build clock (`SOURCE_DATE_EPOCH`, the commit time of
   HEAD) and the version; build once with `uv build`; check that the sdist holds only tracked files; run
   `scripts/check-package.sh` (the package gate, then `python -m scripts.quality wheel-check dist`: `twine check`,
   `check-wheel-contents`, and an install of the wheel on top of the locked dependencies into a clean environment, where
   `aximem --help` runs); write `release-digests.json`: the version,
   tag, epoch, tool versions and the sha256 of each file. Nothing is committed yet, so a re-run does it again: a failure
   anywhere between the stamp and the commit (a gate, the build, Ctrl-C) puts `CHANGELOG.md` and the manifest back to HEAD;
7. the release commit (changelog and manifest; the hooks run, and the integration tests among them refuse a stamped section that
   would give no notes: empty, repeated or longer than a release body takes). The rules for `main` require signed commits:
   the commit is signed by the maintainer's own git configuration, and GitHub signs the merge commit. A refused commit
   restores both paths to HEAD and stops; a re-run is a new release;
8. carry the release commit to `main`. Nothing is pushed to `main`; each part is done only when it is not done, read from
   git and GitHub, so a re-run continues at the first one left:
   1. the release commit is based on the tip of the remote's `main`, which is fetched again for this: the gates and hooks
      since the start take hours (the rules want the pull request up to date, and a release commit is never rebased: if
      `main` moved, the script stops, see "When it stops"). The same question is asked again just before the merge, because
      `main` can move while the checks run;
   2. push it to the branch `release/<version>` (the pre-push gate runs on this push). A branch of that name at the release
      commit is done; at another commit it is an error, because the script never moves or deletes a branch;
   3. open a pull request from that branch into `main`, with a title and a body the script writes (`chore(release): release
      aximem <version> to PyPI`, what the commit changes and what follows; no attribution line). An open or merged pull
      request for the release commit is done;
   4. wait for the checks that the rules for `main` require, read from `repos/Axiumine/aximem/rules/branches/main`, to be
      green on the head of the pull request, on two polls in a row; a red one, a pull request closed or moved, no required
      check at all, and the deadline stop;
   5. merge it with a merge commit: `gh pr merge --merge --match-head-commit <release commit>`. There is no `--admin` and no
      `--auto`: GitHub applies the rules for `main` to this call as to anyone's, and a refusal stops the script;
   6. fetch `main`, find the merge commit (the commit of its first-parent line that has the release commit as second parent),
      check that its tree is the release commit's tree, and move the local branch to it by a fast-forward (the pre-push gate
      of the tag tests the working tree, and refuses a commit that is not the checked-out HEAD). The branch
      `release/<version>` stays on the remote;
9. wait for CI on the merge commit (the push runs of `main` on it), tag it `v0.6.0` (annotated), push the tag. A tag at the
   commit is done, a tag elsewhere is an error; a pushed tag is never moved or deleted;
10. wait for the `release.yml` run that the push of the tag started (rebuild equals the manifest, cosign, SLSA), require a
   bundle for every file, download the wheel and the sdist from the GitHub release into a temporary directory and verify them
   against the manifest;
11. read PyPI again; if it already holds the manifest's files, verify and finish without a dispatch; if it holds other bytes,
    stop, the version is spent. Then run the guard (the five conditions, with the downloaded signed files as `dist`). A
    refusal stops before any dispatch;
12. look at the runs of `publish.yml` for this tag and commit: a live run is waited for; a successful run younger than 30
    minutes means no dispatch (PyPI's CDN may lag); otherwise
    `gh workflow run publish.yml --ref v0.6.0 -f tag=v0.6.0`, find the new run and wait for it (a dispatch is refused while a
    branch of the remote is named like the tag). The wait for the approval of the environment counts against the deadline
    below;
13. the run, in CI: the job `verify` (no id-token, no environment) checks that the run is on the tag and that the tag is the
    commit of the run, downloads the release, verifies the digests and `cosign verify-blob` with the identity of
    `release.yml` at the tag, runs the guard and `dist-check` (the standard library of the tag, no `uv`), checks the digests
    once more and writes the sha256 of every file into its summary. The job `publish` (environment `pypi`, `id-token: write`)
    starts when a reviewer approves, checks the sums again, reads the project JSON of PyPI, takes out of `dist` every file
    that PyPI lists with the same sha256 (a different sha256 fails the run) and uploads the rest with
    `pypa/gh-action-pypi-publish`; with nothing left, the upload is skipped;
14. poll the JSON of PyPI every 30 seconds until it lists every file of the manifest with the same sha256, for `RF_PYPI_LAG_S`
    (30 minutes) counted from the end of the green run, apart from the deadline below. A read that fails (a 5xx, a timeout)
    counts as a read that listed nothing, and is tried again;
15. download each file from `files.pythonhosted.org` (https only), verify it against the manifest and print
    `Release complete`. A re-run after this ends at step 4 with nothing to do.

Every wait is bounded: `RELEASE_POLL_INTERVAL_S` seconds apart (30), and one deadline of `RELEASE_WAIT_TIMEOUT_S` seconds
(28800, eight hours) from the first wait after the merge; the wait for the checks of the pull request has a deadline of its own. At the deadline the script stops with nothing more done and prints the command
that resumes.

## When it stops

Every stop says what failed and prints the command that resumes. The state is read from git, GitHub and PyPI, never from a
file of the script's own, so running `scripts/release-pypi.sh <version>` again continues at the first step that is not done.
A pushed tag is never moved or deleted, and nothing is force-pushed.

| Stop | What it means |
|---|---|
| the release commit was refused | a hook refused it; the changelog and the manifest are restored to HEAD, nothing was pushed, tagged or dispatched; a re-run is a new release, and the version is not spent |
| the push of the release branch was refused | the local release commit survives; a re-run finds it, accepts it as the only commit ahead and pushes it again; nothing is merged or tagged before the branch is on the remote |
| the branch `release/<version>` is on the remote at another commit | an earlier attempt left it. The script never moves or deletes a branch: close its pull request if one is open, delete the branch, re-run. Before any commit exists the same branch refuses a new release at the start |
| a required check is red on the pull request | nothing is merged, tagged or dispatched. If a job was flaky, `gh run rerun <id>` and re-run the script, which finds the branch and the pull request and waits again; otherwise close the pull request, delete the branch, fix the cause on `main` in a pull request, and release again (the version is not spent) |
| the checks did not finish before the deadline, or a required check has no run | the pull request stays open. A re-run waits again. A check with no run after ten minutes means the workflow does not run on pull requests, or the name in the rules is not a job name |
| the rules for `main` require no status check | the script does not merge: nothing would hold the merge until the checks are green. Restore the rule, then re-run |
| GitHub refused the merge | the reason is printed (a required approval or code-owner review that the sole maintainer cannot give, an unresolved conversation, merge commits not allowed). Nobody is exempt and the script has no way around the rules; fix the cause on GitHub and re-run. A refusal caused by the release commit itself, such as a commit without a verified signature, cannot be fixed after the push because the script never rewrites a commit: drop the release commit as in the next row |
| `main` moved past the base of the release commit | the rules want the pull request up to date, and the script never rebases a release commit. It is found when the branch would be pushed, or just before the merge; GitHub would only refuse the merge. Nothing was tagged, so the version is not spent: close the pull request, delete the branch, `git reset --hard axiumine/main` (it drops the unmerged release commit) and release again. A re-run without that is refused as `DIVERGED` |
| the pull request was closed, or its branch moved | a closed pull request is replaced by a new one for the same branch; a branch that moved is the branch of another commit (see above) |
| the pull request was merged by squash or rebase | no merge commit has the release commit as a parent, so there is no commit to tag: the script stops without a tag. The files of `main` are the release's, but the tag is made only on a merge commit; release the next version |
| CI is red on the merge commit | the merge commit is on `main`, no tag, PyPI untouched. If a job was flaky, `gh run rerun <id>` and re-run the script; otherwise fix it on `main` in a pull request and release the next version |
| the signing run of the tag failed | the tag stays and PyPI is untouched. For flaky infrastructure, `gh run rerun <id>` of the run that the push of the tag started (`release.yml` has no manual trigger). A defect in `release.yml` or `publish.yml` at the tag cannot be fixed in place: release the next version |
| the dispatch failed (a `gh` error, 403, 404, or the run not seen within 120 seconds) | nothing was uploaded by the script. A re-run waits for a live run, or dispatches again; a double dispatch is harmless (the runs queue, and an identical upload is the same bytes) |
| the run waits for approval | the status `waiting` and the URL of the run are printed; a reviewer of the environment approves it, and the wait counts against the deadline. A re-run waits on the live run and never dispatches a second. A rejection is a failed run |
| the run was cancelled by a newer dispatch | the script switches to the newer run of the same tag and commit; with no newer run it is handled as a red run |
| the job `verify` refused (guard, cosign, digests, `dist-check`) | red before any approval or upload, PyPI holds nothing. A cause outside the tag (CI status, a GitHub outage, publisher or environment settings) is fixed and dispatched again; a defect in the files at the tag means the next version |
| the run is red after a partial upload (PyPI holds one file of two) | `integrity` accepts a subset of the manifest with equal sha256. A re-run passes the guard, finds no live run and dispatches again; the job `publish` leaves out the file PyPI lists and sends the missing one with the same signed bytes. If PyPI's listing lags and hides the file that was just uploaded, the upload fails on the name: run the script again once PyPI lists it |
| PyPI says a file name was used before | a deleted file keeps its name: the version is spent. Release the next version and list this one in `release-superseded.json`; a blind re-run would only dispatch another red run |
| the run is green and PyPI does not list the files | PyPI's CDN can lag. The script polls for 30 minutes from the green run, then stops with `run succeeded, PyPI not listing yet`. A re-run does not dispatch while the green run is younger than 30 minutes and polls again; later, if PyPI still lists nothing, it dispatches again, which is harmless |
| PyPI holds the version with other digests | the version is spent, nothing is dispatched. Release the next version and list this one in `release-superseded.json` with the sha256 that PyPI serves |
| PyPI holds the version and the remote has no tag | a re-run is refused by the integrity check, a new release by the version being on PyPI. Push the lost tag at the merge commit of the release (not at the release commit) if its digests equal PyPI's, otherwise list the version in `release-superseded.json` |
| PyPI holds every file of the manifest (a re-run after a success) | the integrity, the check of the downloaded copies, `Release complete`, exit 0; nothing is dispatched |
| the script died after the dispatch (Ctrl-C, the network) | a re-run reads the runs of `publish.yml`: a live or recent one is waited for and no second one is dispatched; then PyPI decides |

### A version that sits on PyPI without a tag

A failure around the upload can leave a version on PyPI that no tag and no signature match, and nothing can repair it: PyPI
never accepts a file name twice. The integrity check refuses to build another release on top of it, until the version is
named in `release-superseded.json` at the root of the repository, a JSON list that is empty (`[]`) now:

```json
[
  {
    "version": "0.6.0",
    "files": [
      {"name": "aximem-0.6.0-py3-none-any.whl", "sha256": "<64 lowercase hex characters>"},
      {"name": "aximem-0.6.0.tar.gz", "sha256": "<64 lowercase hex characters>"}
    ],
    "published": "2026-10-23",
    "reason": "PyPI refused a file name the failed run had used",
    "superseded_by": "0.6.1"
  }
]
```

The sha256 are the ones PyPI serves for the files. If PyPI serves other bytes for a listed version, the check refuses it.
The list that counts is the one on the remote's `main`, so a local edit does not excuse a version. Check a file with
`python3 -m scripts.release.superseded check release-superseded.json`.

## Checking a release

Two signatures cover a release, made by two workflows, and each is checked where it lives.

GitHub carries the files `release.yml` signed: the wheel, the sdist, the SBOM (`aximem-<version>.cdx.json`, see
[The SBOM](#the-sbom)), one `.sigstore.json` bundle for each of the three, and the provenance file
`aximem-artefacts.intoto.jsonl`, which lists the sha256 of the three files. A release made before the SBOM was added
(`v0.6.0rc1`) has the wheel, the sdist, their two bundles and the provenance, and no SBOM. To verify them:

```bash
gh release download v0.6.0 --repo Axiumine/aximem --pattern 'aximem-0.6.0*'
cosign verify-blob aximem-0.6.0-py3-none-any.whl \
  --bundle aximem-0.6.0-py3-none-any.whl.sigstore.json \
  --certificate-identity "https://github.com/Axiumine/aximem/.github/workflows/release.yml@refs/tags/v0.6.0" \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

PyPI carries the files that `publish.yml` uploaded, with their PEP 740 attestation, whose identity is `publish.yml` at the
tag. The files are the same bytes as the signed ones: compare the sha256 that PyPI serves (the `digests` of
`https://pypi.org/pypi/aximem/json`, or the page of the file) with the `release-digests.json` committed in the release commit,
or run the script again, which does it and prints `Release complete`:

```bash
bash scripts/release-pypi.sh 0.6.0
```

The keyless signature is recorded in the public Rekor transparency log, with the name of the repository.

The rehearsal on TestPyPI is not part of this check: files on test.pypi.org carry the identity of `publish-testpypi.yml`, and
a version that is on TestPyPI says nothing about PyPI. Nor is the install check (`scripts/smoke-release.sh`): it compares the
bytes an index serves with the manifest of the tag and installs and uses them, and verifies no signature.

## The SBOM

Every release carries a software bill of materials: `aximem-<version>.cdx.json`, CycloneDX 1.5, signed by `release.yml` with
cosign like the wheel and the sdist (`aximem-<version>.cdx.json.sigstore.json`, the same identity) and listed among the
subjects of the SLSA provenance. It is attached to the GitHub release only; it is not uploaded to PyPI, it is in no part of
`release-digests.json` and it is not inside the wheel.

**What it lists.** What `pip install` of the wheel brings: the packages that `uv.lock` locks for the `dependencies` of
`pyproject.toml` and, for the extras the wheel declares (there are none today), for those, and what each of them needs in
turn. The `dev` and `harness` groups are not in it, because a user of the wheel never installs one. It holds one component for
each package, with name, version, purl and the file URLs and SHA-256 that the lock records, and Aximem itself as the root
component with the version of the release (`pyproject.toml` leaves the version dynamic, so `release.yml` takes it from the
manifest). It lists the packages for every platform the lock covers (`pywin32` is in it), not those of one machine, and it
lists the NVIDIA packages that the wheel names (`tensorrt-cu13` and the others): the wheel does not contain them, the user
installs them from NVIDIA's index. It does not list the build backend (`hatchling`, `hatch-vcs`), the GitHub Actions of the
workflows or the models that the server downloads at run time.

**How it is made.** `scripts/release/sbom.py` runs `uv export --frozen --no-default-groups --all-extras --format
cyclonedx1.5 --preview-features sbom-export` (a preview feature of uv, so `release.yml` pins the version of uv and checks
its archive) and changes four things that would make two runs differ or say too much: the serial number (a UUID version 5 of
the content instead of a random one), the time (`SOURCE_DATE_EPOCH` of the release instead of the clock), the root component
(the version and the purl of the release) and the dependencies of the root (the packages `pyproject.toml` names, not the
members of the `dev` group that a runtime dependency also reaches, which uv 0.12.17 counts as direct ones). The same lock,
version and epoch give the same bytes.

**How it is checked.** The step of `release.yml` runs `scripts.release.sbom verify` on the file before anything is signed:
CycloneDX 1.5, one component with a name, a version and a purl for each package that the walk of `uv.lock` reaches from the
dependencies of the project (the walk is the module's own, it does not take uv's word), the root component, and a dependency
graph whose every reference exists. A document that fails stops the run, and so the release. The `sbom` gate runs the same
generator and checker on the lock of the checkout in `pre-push` and requires two runs to give the same bytes, so a new uv or a
lock that the walk does not read fails the push and not the release (a pushed tag is never moved). The release guard
(condition 4) and the integrity check hold an SBOM that a release carries to the same proof as the other files: a whole
bundle that signed the sha256 GitHub holds for the attached file. They do not require one, so that `v0.6.0rc1` stays proven;
a release whose `release.yml` run did not make, check and sign the SBOM has a red run, and the guard refuses a red run.

To check one by hand:

```bash
gh release download v0.6.1 --repo Axiumine/aximem --pattern '*.cdx.json*'
cosign verify-blob aximem-0.6.1.cdx.json \
  --bundle aximem-0.6.1.cdx.json.sigstore.json \
  --certificate-identity "https://github.com/Axiumine/aximem/.github/workflows/release.yml@refs/tags/v0.6.1" \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
# in a checkout of the tag, which holds the uv.lock the SBOM was made from
python3 -m scripts.release.sbom verify aximem-0.6.1.cdx.json --version 0.6.1
```

## Known gap

The one read of PyPI in the shell (`rf_pypi_get`, a `curl` of a constant URL with `--proto =https`) is checked only against
a fake `curl`, because the URL is constant, so no test can point it at a local server. The argv of the call is pinned in the
fake, and the parts that judge the answer (`scripts/release/facts.py`, and `guard pypi-missing` for `publish.yml`) are tested
on real documents. The step of `publish.yml` that reads the same JSON is held by structure tests only. The first release is
the first real read. The rehearsal has the same gap for test.pypi.org (`tp_try_load`, `testpypi-missing` in
`publish-testpypi.yml`), and one more: the trusted publisher of TestPyPI and the creation of the project by a pending publisher
are seen only by the first rehearsal.

## Files

| File | Role |
|---|---|
| `scripts/release-pypi.sh` | the release, step by step; it uploads nothing and dispatches the publish workflow |
| `scripts/lib/release-flow.sh` | the steps that read or change the state of a release |
| `scripts/lib/project.sh` | package name, remote, PyPI hosts, publish workflow and environment |
| `scripts/release-testpypi.sh` | the rehearsal of the upload on TestPyPI; it uploads nothing, makes no release and dispatches `publish-testpypi.yml` |
| `scripts/lib/testpypi-flow.sh` | the steps of the rehearsal that are not those of the release: TestPyPI's host, workflow and environment, its lock and its reads |
| `scripts/smoke-release.sh` | the install check of a release: installs the files an index serves for a version, starts the server from them against a Qdrant of its own and uses it; advisory, needs the GPU, Docker and the models, uploads nothing |
| `scripts/check-package.sh` | what a package must pass before a release |
| `scripts/release/guard.py` | the five conditions, and the reads of the flow |
| `scripts/release/publish.py` | the settings check (`publish-ready`) and the runs of `publish.yml` (dispatch, state, wait) |
| `scripts/release/testpypi.py` | `testpypi-ready` (the settings check for the environment `testpypi`) and `testpypi-run` (the run of `publish-testpypi.yml`) |
| `scripts/release/facts.py` | what git, GitHub and the JSON of PyPI say about a release, and the closed table of the two indexes (`pypi`, `testpypi`) |
| `scripts/release/integrity.py` | the integrity check of every version on PyPI |
| `scripts/release/superseded.py` | the reader of `release-superseded.json` |
| `scripts/release/digests.py` | writes and verifies `release-digests.json` |
| `scripts/release/sbom.py` | makes the SBOM of a release from `uv.lock` and checks its shape |
| `scripts/release/notes.py` | cuts the section of a tag out of `CHANGELOG.md`, as the notes of its GitHub release |
| `scripts/release/ci_green.py` | the CI check of a commit |
| `scripts/release/pull_request.py` | the release pull request: find or open it, wait for the required checks on its head, merge it with a merge commit, and find the merge commit the tag is made on |
| `scripts/release/sdist.py` | refuses an sdist with files that git does not track |
| `.github/workflows/release.yml` | the release notes, the rebuild, the digest check, the signing, the SBOM and the provenance; uploads nothing |
| `.github/workflows/publish.yml` | the verification of the signed files and the upload to PyPI; dispatched by the script on the tag |
| `.github/workflows/publish-testpypi.yml` | `publish.yml` with the listed differences: the same verification and the upload to TestPyPI; dispatched by the rehearsal script on the tag |
