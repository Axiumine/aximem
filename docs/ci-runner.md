# The self-hosted CI runner on the GPU machine

**Three jobs of the release workflow use the runner**, `gpu-tests`, `gpu-model-matrix` and `gpu-mutation` of `.github/workflows/release.yml`, and only for
a pushed release tag or a dry run of `main` started by hand ([release.md](release.md)). No other workflow, job or event uses it.

Aximem's heavy checks need an NVIDIA GPU and a real Qdrant: the integration and end-to-end suites (real TensorRT embedder and
reranker), 100 % coverage, memory budgets, the model matrix and mutation testing. GitHub's hosted runners have no GPU. This page describes the
runner made for those checks: a GitHub Actions runner on the maintainer's GPU PC (`pcgio`), locked down. The repository is
public, so this page says who can run code there and what a job can touch. **The runner has no network guard:** a job can reach
the maintainer's LAN.

| | |
|---|---|
| Decision | The maintainer, December 2026: the GPU PC runs the GPU checks, and the checks must be able to reach the Qdrant cluster. 2026-12-21: no IP protection guard anywhere on the LAN ([why](#what-the-runner-can-reach)) |
| Runner | `actions/runner` 2.338.2, registered to `Axiumine/aximem` (repository level, so it can serve no other repository), name `pcgio-gpu`, labels `self-hosted, Linux, X64, gpu` |
| Workflow | `.github/workflows/release.yml`, the only workflow that uses this runner, and in it only the jobs `gpu-tests`, `gpu-model-matrix` and `gpu-mutation` |
| Installed by | `scripts/runner/install-runner.sh`, run once by the maintainer as root ([Installing](#installing)) |
| Turned off by | `sudo systemctl disable --now aximem-ci-runner` ([Runbook](#runbook)); while it is off a release waits at `gpu-tests` |

## The rule

The repository is public, so the rule is narrow, and tests hold each part of it
(`tests/architecture/test_gpu_release_jobs.py`, `tests/architecture/test_workflows.py`):

* exactly **one** workflow file, `release.yml`, and exactly **three** jobs of it, `gpu-tests`, `gpu-model-matrix` and `gpu-mutation`, run on a
  self-hosted runner, with the fixed labels `[self-hosted, linux, gpu]`;
* they run only `if: github.event_name == 'push' || github.ref == 'refs/heads/main'`: a pushed tag `v*.*.*` (the only push the
  workflow listens to) or a manual run of `main`; never a pull request, and the workflow has no `pull_request`,
  `pull_request_target`, `workflow_run`, `schedule` or `repository_dispatch`;
* a read-only token for the workflow and no `permissions` of their own, no secret anywhere, no `container`, no `services`, no
  Docker or Podman, no cluster of the LAN; every action pinned to a commit; a checkout that forgets the token;
* they call only the gates that need the GPU (`tests`, `coverage`, `memray`, `model-matrix`, `mutation`) and a handful of fixed
  commands (`scripts/release/previous-release.sh`, which only reads the tags, is one); Qodana
  and the three-node cluster suite, which need Docker and a secret, run in `scripts/release.sh tag` before the tag;
* they run strictly one after the other, after the static checks and before the build: a job never starts when an earlier one
  failed or was left out.

A change that widens any of these fails those tests, and has to change the test and say why in the same commit.

## What runs there

| Job | Steps | Time limit |
|---|---|---|
| `gpu-tests` | the preflight (free VRAM), `uv sync --locked`, a Qdrant node of the job, `gate tests`, `gate coverage`, `gate memray`, stop the node | 240 minutes |
| `gpu-model-matrix` | the same preflight, install and node (the whole history is fetched, for the tags), the name of the previous release, then `gate model-matrix`, which runs only when a file of the models changed since that release, stop the node | 240 minutes |
| `gpu-mutation` | the same preflight, install and node, then `gate mutation` on the functions of `app/` that changed since the previous release, stop the node | 300 minutes |

The base of the mutation run and of the model matrix is the release tag (`vX.Y.Z`; a release candidate is no release) that comes
before the one being built in version order; for a dry run of `main` it is the latest release tag. Both jobs name it with the one
script `scripts/release/previous-release.sh`, which writes the commit of that tag to the job's environment file as `MUTATION_BASE`
or `MODEL_MATRIX_BASE`. With no earlier release tag the job sets no `MUTATION_BASE`, and the gate keeps what it does without a base
(`base_ref` in `scripts/quality/testing.py`: the merge base of `HEAD` with the remote `main`, which for a tag on `main` is `HEAD`
itself), so it reports `SKIP`; with no earlier release tag and no `MODEL_MATRIX_BASE`, the model matrix runs. The coverage gate
reads the data of `tests` alone here: the cluster suite (`e2e-qdrant`) is not run on the runner.

### The model matrix job

`gpu-model-matrix` holds every supported embedder and reranker to its CPU reference (`tests/models`,
[the gate](quality-gates.md#the-model-matrix-gate)). It needs no Docker: the Qdrant node of the job (below) is the server of the
pairs, and the gate takes that node (`AXIMEM_TEST_QDRANT_URL` set) in place of asking Docker for one; Docker is asked only when no
node is given.

* **It is never left out by a condition.** A job that an `if` leaves out leaves out every job after it (`gpu-mutation`, `build`,
  the release, the upload). The job has the `if` of the other GPU jobs and nothing about the models: **the gate** decides. It runs
  the matrix when `git diff --name-only $MODEL_MATRIX_BASE HEAD` touches `MATRIX_INPUTS` (`scripts/quality/model_matrix.py`), and
  otherwise reports `SKIP` with the reason, which is a pass.
* **The input `model_matrix`** of a run of `main` by hand sets `MODEL_MATRIX_FORCE=1` for the gate, which then runs whatever changed:
  `gh workflow run release.yml --ref main -f model_matrix=true`. A pushed tag has no inputs, so a release never forces it.
* **The first run that runs the matrix is slow and big.** It downloads the files of every model from Hugging Face (the runner
  reaches it, see below), then builds one TensorRT engine for each of the 24 models, and again after a TensorRT or model change.
  The model files and the engines stay on the runner (the model files in `/var/lib/aximem-ci/cache`, the engines under `data`: see
  [The disk fills up](#runbook)), so the next run that runs the matrix only builds what changed. Its time has not been measured on
  the runner yet: 240 minutes is the limit set before the first run, to be read against the first real one. `job-started.sh` fails a
  job when the disk has less than 20 GiB free, and the first matrix run fills the cache with all the models.

What does **not** run there, and runs in `scripts/release.sh tag` on the maintainer's machine, before the tag exists:

* **Qodana** (Docker, and a token from a secrets manager, which the runner does not have);
* **`e2e-qdrant`**, the three-node cluster suite (the node-control tests stop, kill and start Qdrant nodes, which needs Docker;
  Docker for the runner user can only be rootless Docker or Podman, which needs `newuidmap`, a setuid program that a job
  cannot use under `no_new_privs`, and the runner user must never join the `docker` group, which is root on the PC).

A dry run of `release.yml` does not cover those two ([release.md](release.md)).

## The Qdrant node of a job

The first run on the runner showed that the LAN cluster is the wrong server for the suites: a snapshot belongs to one node and the
cluster's address answers from any (the backup, restore and standalone tests got 404), the same suites take 30 minutes on it
instead of 5, and the maintainer decided on 2026-12-09 that no gate touches the cluster. A developer machine gets a throwaway single
node from Docker; the runner has no Docker and may not have it (see above), so every job starts the same server version as a plain
process of its own: `python3 -m scripts.runner.qdrant_node start` downloads the static (musl) release binary from GitHub, checks it
against a SHA-256 pinned in the script, unpacks it without any file owner (the job is root of a user namespace that cannot map
owners, and a tar that tries fails), and starts it on `127.0.0.1` with a random port and a random API key that live as long as the
job. The node keeps its data in memory (`/dev/shm`, as the Docker node of a developer machine does with `--tmpfs`): the suites create
and drop collections for every test, which takes 0.1 s in memory and 5 s on a disk, so the same run took hours on the first try. It writes `AXIMEM_TEST_QDRANT_URL` and `AXIMEM_TEST_QDRANT_API_KEY` to the job's environment file (the key is masked in the
log), which is how the gates learn that "a server that already runs" is there (`tests/qdrant_support.py` and its guard, which makes
a run refuse to touch `aximem_memories*`, are the ones the suites already use). `qdrant_node stop` runs at the end of the job,
whatever happened, and the runner ends any process of a job that carries its tracking id, so a cancelled job leaves no node behind.
Raising the Qdrant version means changing `VERSION` and `SHA256` there together with `IMAGE` in `tests/qdrant_support.py`; a test
fails when they differ.

## Who can run code on the runner

A job on this runner runs on the maintainer's PC, so whoever can start one can run arbitrary code there. The only events that
start one are those that need **write access to the repository**:

| Event | Runs? | Why |
|---|---|---|
| Push of a tag `v*.*.*` | yes | Only writers can push a tag. `scripts/release.sh tag` pushes it from the tip of `main`, after its local gates |
| Manual run (`workflow_dispatch`) on `main` | yes | Only writers can start it: the dry run of a release. The `if` is true for `refs/heads/main` |
| Manual run on any other branch | no | The `if` is false: the three GPU jobs are left out, and so is every job after them |
| Push to a branch, pull request (from this repository or a fork), Dependabot | no | The workflow does not listen to them. Of the other workflows, `pr-agent.yml` only calls the shared PR-Agent review, and `ci.yml` runs on GitHub-hosted runners only. No job of a pull request may ask for `self-hosted, Linux, X64`: this runner has those labels too |
| `pull_request_target`, `workflow_run`, `schedule`, `repository_dispatch`, comments | not present | Nothing can start it from outside the repository or on its own |

The concurrency group is `release-${{ github.ref }}` with `cancel-in-progress: false`: a second run of the same ref waits for
the first. "One GPU job at a time" comes from there being **one runner**, which runs one job at a time; the preflight then waits
for the GPU memory that the live service and other processes use.

The workflow file that runs is the one **at the commit of the tag**. A writer can push a tag `v1.2.3` at any commit, including one
whose `release.yml` was changed, and that file runs on the runner; the tests guard the file on `main`, not another commit's. That
is why the people with write access are part of the trust base (below), why the environment `pypi` has required reviewers and
accepts only `v*.*.*` tags, and why `main` takes changes only by pull request.

## Repository settings (checked 2026-12-09)

| Setting | Value | Done by |
|---|---|---|
| Actions, fork pull request workflows from outside collaborators | require approval for **all** outside contributors (`all_external_contributors`) | already set; no change made |
| Default workflow permissions | read only; Actions cannot approve pull requests | already set; no change made |
| Allowed actions | all (every action in the workflows is pinned to a commit by a test) | unchanged |
| Runner groups (organisation Axiumine, Team plan) | not used: the runner is registered at **repository** level, so it serves `Axiumine/aximem` only. The organisation's `Default` group is open to all repositories, so an organisation-level runner there would not be restricted | nothing to do |

## What the runner can reach

**There is no network guard.** The maintainer's decision of 2026-12-21: no IP protection guard anywhere on the LAN
infrastructure. Keeping them cost too much time, and CI code already runs against the production database. The nft table
`inet aximem_ci_guard`, its unit and the `IPAddressAllow`/`IPAddressDeny` lines of the units are gone, and
`install-runner.sh install` removes them from a host that still has them.

What is left is the network namespace of `pasta`, which filters nothing but is not the network of the PC:

| Destination | From a job |
|---|---|
| Every other machine of the LAN, the gateway, the Qdrant cluster, the resolver, on any port, over IPv4 | reachable |
| The public Internet over IPv4 (GitHub, PyPI, NVIDIA's index, Hugging Face, ...) | reachable |
| The services of this PC on loopback (the Aximem MCP on `8020` and its metrics `9464`, a local model server, databases) | not there: the job has a loopback of its own |
| The services of this PC on its LAN address (SSH, `node_exporter`, ...) | not there: `pasta` gives the namespace that address as its own |
| The services of this PC that listen on every address, through another address of the PC (a Docker bridge) | reachable |
| IPv6 | nothing: `pasta` runs with `-4` |
| Servers the job starts itself on loopback (the suites start many on random ports) | work, inside the job's own namespace |

The unit starts the runner under `pasta` (package `passt`, the user-mode networking that rootless Podman uses). The job gets a
private loopback and one interface whose traffic `pasta` carries as ordinary connections of the runner user. `pasta` runs without
port forwarding in either direction (`-t none -u none -T none -U none`), without the mapping of the gateway to the host
(`--no-map-gw`) and IPv4 only (`-4`). Inside the namespace the job's process is "root" of a user namespace that maps to the runner
user, with every capability dropped and `no_new_privs` set (`setpriv --no-new-privs --bounding-set=-all`); outside it is the
unprivileged `aximem-ci`.

The namespace has a loopback of its own, so a resolver on `127.0.0.53` is not reachable from a job: `/etc/resolv.conf` must name a
resolver outside loopback, and the installer refuses otherwise.

### Proof

`scripts/runner/check-runner.sh` runs on the installed runner, with the sandbox, the user and the network of a job
(`aximem-ci-check.service`). The installer runs it at the end; the maintainer can run it any time with
`sudo scripts/runner/check-runner.sh`. It checks what a job needs and that no service on loopback of the PC is visible (it lists
the loopback TCP listeners of the PC at that moment with `ss`, so every one of them, known or not, is tried). It does not check the
LAN.

```
== Qdrant
PASS  GET https://qdrant.example.lan:6333/collections with the key answers HTTP 200
== What a job needs
PASS  https://github.com answers HTTP 200
PASS  https://pypi.org/simple/ answers HTTP 200
PASS  https://huggingface.co answers HTTP 200
PASS  a server of the job on a random loopback port accepts a connection
== What a job must not reach
PASS  live service on loopback: 127.0.0.1:8020 is refused
PASS  live service on loopback: 127.0.0.1:8090 is refused
PASS  live service on loopback: 127.0.0.1:8091 is refused
PASS  live service on loopback: 127.0.0.1:9464 is refused
PASS  listener of this PC: 127.0.0.1:5432 is refused
  ... one line for each of the loopback listeners of the PC ...
PASS  NN loopback listeners of this PC were taken from /run/aximem-ci/targets and tried
check-runner.sh: the runner reaches what it needs and no loopback service of this PC
```

## The sandbox of the unit

All three units that run job code (the runner, its one-time registration and the check) share one fragment,
`scripts/runner/units/sandbox.conf`, so the check sees what a job sees. `systemd-analyze security` rates the runner unit 4.0
("OK") with the GPU and the network namespace it needs.

| What | How |
|---|---|
| Who | the system user `aximem-ci`: no login shell, locked password, no sudo, no supplementary group (not `docker`, not `video`: the GPU device nodes are open to every user on this PC) |
| Privileges | `no_new_privs` and no capability for the job (`setpriv` in `ExecStart`; the unit cannot set `NoNewPrivileges=` because the AppArmor profile of pasta then refuses to start the job), `CapabilityBoundingSet=` empty, `RestrictSUIDSGID=yes`, `LockPersonality`, no realtime |
| Files | `ProtectSystem=strict`; only `/var/lib/aximem-ci` is writable; `ProtectHome=yes` hides `/home` and `/root`; `InaccessiblePaths` hides `/media`, `/mnt`, `/srv`, `/var/backups` and `/etc/aximem-ci` (so the live Aximem data, the dev checkouts and the backups are not visible); a private `/tmp` |
| Processes | `ProtectProc=invisible`: it does not see other users' processes; `KillMode=control-group` kills everything of a job when the unit stops |
| Devices | `DevicePolicy=closed` with the NVIDIA nodes and `/dev/net/tun` allowed |
| Kernel | no modules, no kernel log, no clock, no hostname, no control groups |
| Memory and CPU | `MemoryMax=24G` (this PC has 59 GiB and the live services come first), `TasksMax=4096`, `Nice=10`, `CPUWeight=50`, `OOMScoreAdjust=500`: under pressure the runner's jobs die before the live Aximem service |
| After each job | `job-completed.sh` removes the checkout and `/tmp`; the caches stay |
| Before each job | `job-started.sh` checks the runner's files against the manifest taken at install and the free disk |

Not set, and why: `ProtectKernelTunables` (`pasta` writes the ping range of its own namespace), `MemoryDenyWriteExecute` (CUDA and
TensorRT compile code at run time), `PrivateDevices` and `RestrictNamespaces` (`pasta` is a user, network and mount namespace),
and no `SystemCallFilter` (a profile broad enough for CUDA adds little; a candidate for later).

The runner's own files live in the state directory and are owned by `aximem-ci`, because the runner writes next to them. It does
not update itself (`--disableupdate`): the release is pinned in `install-runner.sh` by version and SHA-256 and unpacked after
the checksum matches. A job could change those files; `job-started.sh` fails the **next** job when one differs from the manifest.
That is a tripwire, not a wall: the first malicious job already had everything the runner user has (see below).

## The Qdrant key

**Since the jobs run on a node of their own (above), they no longer use this key**; the installer still takes it, and the file
below is still read by the runner service, so the key is still in the environment of a job until a
later install leaves it out (the first hardening below). What follows describes that state.

The runner's service had the settings `AXIMEM_TEST_QDRANT_URL` and `AXIMEM_TEST_QDRANT_API_KEY`. The repository holds no secret, by policy, so the key is
**not** a GitHub secret. It lives in `/etc/aximem-ci/runner.env` (mode `0640`, `root:aximem-ci`), the `EnvironmentFile` of the
unit. The installer copies the two values from a file the maintainer names (`--qdrant-env-file`, for example the `.env` of a clone); it
reads the file with `grep`, never sources it, and never prints the key. A second run keeps the installed file.

What it means, in plain words: **the key is the cluster key.** It opens every collection of the cluster, including the live
`aximem_memories*` of this PC and the other projects' data. A job on the runner can read it (it is in the job's environment) and
could delete collections or send it to any public host. The jobs that use the runner are therefore limited to events that people
who can already write to the repository start, and the Qdrant side has the backups it has (the live Aximem service has its own backup
timer and export).

Hardening to do next, in this order:

1. **A key that cannot hurt.** Qdrant 1.20 supports JWT tokens with collection-level access. A token limited to collections of the
   test prefix (read the Qdrant documentation for whether it takes a prefix or a list of names) and valid for a limited time
   turns "a malicious job can delete the memory" into "a malicious job can delete test collections". If the cluster's
   authorisation cannot express that, a separate small Qdrant node for tests does the same. This is the real fix; the rest is
   containment.
2. Rotate the cluster key when the runner is first installed and whenever a job of unknown trust ran (below).

## GPU sharing

The card is shared with the live Aximem service (about 2.7 GiB), a local model server and other test runs: on 2026-12-09
it had 1.6 GiB free during a session. Every job starts with `scripts/runner/preflight.py`: it needs 6 GiB free
(`AXIMEM_CI_MIN_FREE_VRAM_MIB`; one pytest process with the real models holds about 4.5 GiB), waits up to ten minutes
(`AXIMEM_CI_GPU_WAIT_SECONDS`) for it, and then fails with the cause, naming the processes that hold the memory when it can see
them, and with the Qdrant node's answer: 200, or "refuses the key" or "cannot be reached". A job cannot be stopped from taking the
rest of the VRAM once it runs; the host memory limit above protects the PC, and the live service keeps what it already holds.

**Before a release, stop the worker LLM services of the PC** (the local model servers that share the card), and leave them stopped
until `gpu-mutation` has ended ([release.md](release.md#before-you-tag-free-the-gpu)): the three jobs hold the card for hours, and the
preflight is only a check at the start of each one, so a service that starts later can make a test or a mutant fail for lack of memory.

## Installing

Everything that needs root is one command for the maintainer. It needs a registration token, which GitHub gives to a repository admin
and which is valid for one hour and one use:

```bash
t=$(mktemp) && gh api -X POST repos/Axiumine/aximem/actions/runners/registration-token --jq .token > "$t" \
  && sudo scripts/runner/install-runner.sh install --token-file "$t" --qdrant-env-file /path/to/clone/.env; rm -f "$t"
```

(`/path/to/clone/.env` is the git-ignored file that holds the two `AXIMEM_TEST_QDRANT_*` lines; any file with those two
lines works.) The token goes through a file, not an argument, so it is not in the process list; the installer deletes the file
when it has read it, hands the token to the registration through a root-only file in `/run` (a tmpfs) for the seconds the
registration takes, and never writes it to a disk.

`install-runner.sh install --dry-run` shows everything it would do and checks the preconditions without root; run it first.
On pcgio on 2026-12-09 it reported that all of them were met.

What it does, in order:

1. Checks the preconditions and lists every missing one at once (nothing is changed before that).
2. Creates the group and the user `aximem-ci` (system, `/usr/sbin/nologin`, password locked). An existing user in a privileged
   group (`docker`, `sudo`, `adm`, ...) or with a login shell is refused.
3. Makes `/var/lib/aximem-ci` (0750) and the directories of the runner, the caches and the home, `/etc/aximem-ci` and
   `/usr/local/libexec/aximem-ci`.
4. Downloads the pinned runner release, checks its SHA-256 and unpacks it; writes the manifest that `job-started.sh` uses.
5. Installs the helper scripts (root-owned, not writable by the runner) and `runner.env`.
6. Writes the three units (`aximem-ci-runner`, `-register`, `-check`).
7. On a host that still has the network guard of an older install, [removes it](#removing-the-old-network-guard).
8. Runs `systemd-analyze verify` on the units, registers the runner (`--disableupdate`, label `gpu`), enables the runner, and runs
   `check-runner.sh`.

Every file it replaces is copied first to `/var/backups/aximem-ci/<run>/files/...`, with a manifest. It is safe to run again: a
file that did not change is left alone (`unchanged`), a second run with a new token and `--reregister` replaces the registration.
`install-runner.sh rollback` undoes the last run (`--all`: every run), `install-runner.sh status` says what is installed.

The preconditions it refuses on (so the maintainer is not surprised): a missing tool, no NVIDIA device, user namespaces disabled or
restricted by AppArmor, no resolver outside loopback in `/etc/resolv.conf`, a Qdrant URL that is not `https`, less than 40 GiB
free, a state directory under `/home`, `/media` or `/mnt` (the unit hides them), a bad checksum.

The options `--dns` and `--qdrant-ip` of older versions are accepted and ignored (they only fed the guard), and so is
`check-runner.sh --lan-host`.

### Removing the old network guard

`install` does it by itself, in an order that keeps the runner running, and does not restart the runner:

1. the units are written without `Requires=aximem-ci-guard.service`, and `systemctl daemon-reload` reads them;
2. a running runner gets its addresses back: `systemctl set-property --runtime aximem-ci-runner.service IPAddressAllow=any`;
3. only now `systemctl disable --now aximem-ci-guard.service` (stopped while a unit still required it, it would stop the runner);
4. the table `inet aximem_ci_guard` is deleted, if it is still loaded;
5. the unit file, `guard.sh` and `net.conf` are removed (saved first, like every file the installer changes).

## Runbook

**Turn it off, now.** One command, and nothing else of the PC changes:

```bash
sudo systemctl disable --now aximem-ci-runner
```

The runner goes offline at GitHub; a job that is running is killed; queued jobs wait, and a release started meanwhile waits at
`gpu-tests` (there is no way to publish without the runner short of changing `release.yml` by pull request, which the tests make
you justify). To remove everything:
`sudo scripts/runner/install-runner.sh rollback --all --purge` (then delete the runner at GitHub if it is still listed:
`gh api -X DELETE repos/Axiumine/aximem/actions/runners/<id>`; `gh api repos/Axiumine/aximem/actions/runners` lists the ids).

**The runner shows offline.** `systemctl status aximem-ci-runner`, then `journalctl -u aximem-ci-runner -e`. Common causes:
`pasta` could not start (user namespaces disabled or restricted); the PC has no network; the runner is not registered (exit
status 78 stops the restarts) or was removed at GitHub. Run `sudo scripts/runner/check-runner.sh` to see what a job can reach.

**A job fails in the preflight.** It says why: the GPU is busy (and who holds it). Nothing to fix in the repository. **A job fails in
`Start a Qdrant node for this job`.** The step prints why: the download from GitHub failed or its SHA-256 differs from the pinned one,
or the node did not answer in 90 s (the end of its log is printed).

**The disk fills up.** The caches are in `/var/lib/aximem-ci/cache` (uv, the managed Python, Hugging Face models; the TensorRT
engines are under `data`). The user has no shell, so stop the runner, delete the directory you want, start it:
```bash
sudo systemctl stop aximem-ci-runner && sudo rm -rf /var/lib/aximem-ci/cache/uv && sudo systemctl start aximem-ci-runner
```
(they are rebuilt by the next job, the first run after that is slow). `job-started.sh` fails a job below 20 GiB free.

**Upgrade the runner.** The release is pinned; GitHub stops accepting a runner that is many versions old. Change `RUNNER_VERSION`
and `RUNNER_SHA256` in `scripts/runner/install-runner.sh` (the checksum is in the release notes of `actions/runner`; check it
against the downloaded file), merge it, and run `sudo scripts/runner/install-runner.sh install` again: it unpacks the new
release over the old one, keeps the registration and rewrites the manifest.

**Rotate the registration.** The registration token is single use and expires in an hour, and is never stored, so there is nothing
to rotate on the PC. To re-register (a leaked `.credentials`, a renamed runner), run the install command again with `--reregister`.

**Rotate the Qdrant key.** Change it in the cluster, put the new value in the git-ignored `.env` and in the other places that
use it, run `install-runner.sh install --qdrant-env-file <file>` (the changed `runner.env` is written, the old one saved) and
`sudo systemctl restart aximem-ci-runner`. Rotate it whenever a job of unknown trust may have run, and once when the runner is first installed.

**After a suspicious job.** Stop the runner, rotate the Qdrant key, delete the state directory's `runner/` and `home/`
(`rollback --purge`, then install again), and read `journalctl -u aximem-ci-runner`.

## Known risks

Written down so that nobody has to guess what is accepted:

* **The Qdrant key is the cluster key and a job sees it.** A malicious job, or a compromised dependency that a pull request pulls
  in, could delete or read any collection of the cluster, and send the key to any public host. Mitigations are the backups and
  the key rotation in the runbook. The fix is a scoped key (above).
* **People with write access are trusted.** They can add a workflow to a branch or a pull request that asks for the runner's
  labels, or push a tag at a commit whose `release.yml` was changed, and run it there; the tests guard the files on `main`, not
  those of another commit. A compromised account of a writer is a compromised runner. Two-factor authentication is required in the
  organisation.
* **The LAN and the public Internet are open to jobs.** A malicious job can reach every other machine of the maintainer's network
  and any host of the Internet, with the key in its environment. Accepted by the maintainer on 2026-12-21.
* **It is not a virtual machine.** A job runs on the PC's kernel with unprivileged user namespaces enabled (this host's default);
  a kernel exploit from a job would be a local exploit on the PC. The unit removes what it can; a microVM would remove the class.
* **A job can use all of the VRAM.** The preflight is a courtesy at the start, not a limit. The live service keeps what it holds,
  but a job can make a later allocation of the live service fail.
* **The tripwire is not a wall.** A job can leave changed runner files behind; the next job fails on the manifest, but the worker
  that checks it could itself have been replaced. The assumption is that a malicious job already had the key; the response is the
  runbook above, not the manifest.
* **Nothing here was run as root.** The units, the user and the real LAN could not be exercised by the session that wrote this.
  What was proved without root: the installer with all its files, modes, backup, rollback and secret handling in a scratch root;
  the hooks and the preflight; `systemd-analyze security` and `verify` on the rendered units (only "file does not exist" for the
  scratch root). The first install on the PC is the first run of the units: the installer runs `check-runner.sh` at the end and
  stops the runner from being relied on when it fails, and the first `check-runner.sh` output is the proof to read.
