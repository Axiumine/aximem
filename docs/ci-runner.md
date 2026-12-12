# The self-hosted CI runner on the GPU machine

Aximem's heavy checks need an NVIDIA GPU and a real Qdrant: the integration and end-to-end suites (real TensorRT embedder and
reranker), 100 % coverage, memory budgets and mutation testing. GitHub's hosted runners have no GPU and cannot reach the
maintainer's Qdrant cluster (a private LAN address), so those checks ran only in the `pre-push` hook of the
machine that pushed, and nothing stopped a pull request from merging before the full pass.

This page describes the one runner that changes that: a GitHub Actions runner on the maintainer's GPU PC (`pcgio`), locked down,
that runs `.github/workflows/gpu-ci.yml` and reports its two checks on the pull requests that promote code. The repository is
public and the PC has the maintainer's LAN around it, so most of this page is about what the runner is **not** allowed to do.

| | |
|---|---|
| Decision | The maintainer, December 2026: the GPU PC runs the GPU checks, and the checks must be able to reach the Qdrant cluster. The old rule "never add a self-hosted runner" is replaced by the narrower rule below |
| Runner | `actions/runner` 2.338.2, registered to `Axiumine/aximem` (repository level, so it can serve no other repository), name `pcgio-gpu`, labels `self-hosted, Linux, X64, gpu` |
| Workflow | `.github/workflows/gpu-ci.yml`, the only workflow that runs on it. Checks: `gpu gates (tests, coverage, memory)` and `gpu mutation (changed modules)` |
| Installed by | `scripts/runner/install-runner.sh`, run once by the maintainer as root ([Installing](#installing)) |
| Turned off by | `sudo systemctl disable --now aximem-ci-runner` ([Runbook](#runbook)) |
| Status | **Not installed yet.** Everything here is written, tested without root and waiting for the maintainer's command |

## The rule

`AGENTS.md` used to say: never add a self-hosted runner, a schedule, or a GPU or Docker job to `.github/workflows`. It now says:

* exactly **one** workflow runs on a self-hosted runner, `gpu-ci.yml`, with the fixed labels `[self-hosted, linux, gpu]`;
* it runs only on a push to `dev`, `staging` or `main` and on a pull request from a branch **of this repository**; a Dependabot
  pull request runs only after the maintainer has put the label `run-gpu` on it;
* it has a read-only token and no secret, no `pull_request_target`, no `workflow_run`, no schedule, no container and no Docker;
* it calls only the gates that need the GPU (`tests`, `coverage`, `memray`, `mutation`), and every action is pinned to a commit;
* any other self-hosted workflow, schedule or GPU or Docker job in a hosted workflow is still forbidden.

`tests/architecture/test_workflows.py` holds the hosted workflows and `tests/architecture/test_gpu_ci_workflow.py` holds this
one; a pull request that widens any of the above fails them, and has to change the test and say why in the same commit.

## What runs there

| Job (check name) | Steps | Needs |
|---|---|---|
| `gpu gates (tests, coverage, memory)` | preflight (free VRAM), `uv sync --locked`, a Qdrant node of the job, `gate tests`, `gate coverage`, `gate memray` | GPU |
| `gpu mutation (changed modules)` | the same preflight, install and node, then `gate mutation` on the functions of `app/` that the change touches (left out when it touches no module of `app/`; the job names the base of its event in `MUTATION_BASE`) | GPU, hours |

The mutation job runs only for a change into `dev`. A promotion into `staging` or `main` carries changes that the job already
mutated on their way into `dev`, and mutating the functions of a whole promotion takes hours for nothing, so the job's condition
leaves it out there. The check stays required on `staging` and `main`: a job that its condition leaves out counts as passed for the
ruleset. The gates job runs for every target.

What does **not** run there, and stays in the manual `stage promotion` and in `pre-push`:

* **The node-control tests** (`tests/cluster`: stop, kill and start Qdrant nodes). They need Docker, and Docker for the runner user
  can only be rootless Docker or Podman. That needs `newuidmap`, a setuid program, which the job cannot use
  (it runs with `no_new_privs`), and the runner user must never join the `docker` group (that is root on the PC). Loosening the unit
  for one suite is the wrong trade; if the maintainer wants them in CI, the safe shape is a second, separate unit with its own
  user, not this one. They also must never touch a live node, which the plan already says.
* **Qodana** (Docker, and a token from a secrets manager, which the runner must not reach).
* `e2e-qdrant` (the same Docker cluster), until the faster-gates work splits it.

### The Qdrant node of a job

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

Until the stage names of the faster-gates work (`stage <name>`) are merged, the workflow calls the gates by name. Moving to the
stage names is a one-line change per step, and the test that holds the file names the gates, so it will say what to change.

## Who can run code on the runner

A job on this runner runs with the Qdrant key in its environment, on the maintainer's PC. Whoever can start a job can run arbitrary
code there. So the triggers are the ones that need **write access to the repository**, and the rest is refused:

| Event | Runs? | Why |
|---|---|---|
| Push to `dev`, `staging`, `main` | yes | Only writers can push; the three branches take changes only through pull requests |
| Pull request from a branch of this repository | yes | Only writers can make such a branch. The `if` of every job checks `head.repo.full_name == github.repository` |
| Pull request from a fork | **no** | The `if` is false. The repository also asks for approval of every outside contributor's workflow, and a fork's workflow file is not used for `pull_request_target`, which the workflow does not have |
| Dependabot pull request | only with the label `run-gpu` | A dependency bump runs new third-party code on the runner. The maintainer reads the diff of `uv.lock`, then labels it. Removing the label stops later runs |
| Any other label added | no | `labeled` starts a run only for `run-gpu` |
| `pull_request_target`, `workflow_run`, `schedule`, `workflow_dispatch`, comments | not present | Nothing can start it from outside the repository or on its own |

A pull request from a branch of this repository can **change `gpu-ci.yml` itself** and run its own version. That is why the
people with write access are part of the trust base (below), and why `main`, `staging` and `dev` have rules that need a pull
request, signed commits and passing checks.

The concurrency group is `${{ github.workflow }}-${{ github.ref }}` with `cancel-in-progress: false`. One group for the whole
workflow would be wrong: GitHub keeps only one *pending* run per group and cancels the others, which would leave the required
check of an older pull request cancelled. Per ref, a newer run of the same pull request waits for the older one, and different
pull requests queue at the runner. "One GPU job at a time" comes from there being **one runner**, which runs one job at a time;
the preflight then waits for the GPU memory that the live service and other processes use.

### Repository settings (checked 2026-12-09)

| Setting | Value | Done by |
|---|---|---|
| Actions, fork pull request workflows from outside collaborators | require approval for **all** outside contributors (`all_external_contributors`) | already set; no change made |
| Default workflow permissions | read only; Actions cannot approve pull requests | already set; no change made |
| Allowed actions | all (every action in the workflows is pinned to a commit by a test) | unchanged |
| Runner groups (organisation Axiumine, Team plan) | not used: the runner is registered at **repository** level, so it serves `Axiumine/aximem` only. The organisation's `Default` group is open to all repositories, so an organisation-level runner there would not be restricted | nothing to do |

## What the runner can reach

The aim: GitHub, the package indexes and the Qdrant node, nothing else of the maintainer's network and none of the services of the PC.

| Destination | From a job |
|---|---|
| Qdrant node `192.168.77.212`, TCP `6333` | reachable |
| The resolver `192.168.77.230`, port `53` | reachable |
| The public Internet over IPv4 (GitHub, PyPI, NVIDIA's index, Hugging Face, ...) | reachable |
| Any other port of the Qdrant node or of the resolver | refused |
| Every other machine of the LAN, the gateway, the Docker bridges (`10/8`, `172.16/12`, `192.168/16`, `169.254/16`, `100.64/10` and every network the PC is attached to) | refused |
| The services of this PC on loopback (the Aximem MCP on `8020` and its metrics `9464`, a local model server, databases, every other listener, known or not) | refused |
| The services of this PC on its LAN address (`node_exporter` `9100`, SSH `22`, ...) | refused |
| IPv6 | nothing |
| Servers the job starts itself on loopback (the suites start many on random ports) | work, inside the job's own namespace |

Three layers, so that one failing does not open the LAN:

1. **A network namespace of its own.** The unit starts the runner under `pasta` (package `passt`, the user-mode networking that
   rootless Podman uses). The job gets a private loopback and one interface whose traffic `pasta` carries as ordinary
   connections of the runner user. Nothing of the PC's loopback is in that namespace, so the live services are not "blocked by a
   port list": they are not there. This replaces the idea of a rule that allows loopback and denies a list of ports, which would
   miss every service that nobody listed: on 2026-12-09 this PC listened on 62 TCP ports, 48 of them on loopback and 27 of those in the ephemeral range
   (development tools), and any list would have been wrong a minute later. `pasta` runs without port forwarding in either
   direction (`-t none -u none -T none -U none`), without the mapping of the gateway to the host (`--no-map-gw`) and IPv4 only
   (`-4`). Inside the namespace the job's process is "root" of a user namespace that maps to the runner user, with every
   capability dropped and `no_new_privs` set (`setpriv --no-new-privs --bounding-set=-all`); outside it is the unprivileged `aximem-ci`.
2. **An nft table keyed on the runner user** (`inet aximem_ci_guard`, `scripts/runner/guard.sh`, loaded by
   `aximem-ci-guard.service`, the same pattern as `aximem_guard` for the metrics port). It sees every connection that leaves
   the PC for a job, because they all leave from `pasta` as that uid: the Qdrant port and the resolver port are accepted, anything
   local to the PC, any IPv6, any private or reserved range and any network of the PC is rejected, the rest is accepted. The
   runner unit requires the guard and checks it is loaded before every start.
3. **`IPAddressAllow` and `IPAddressDeny` in the unit**, enforced by the kernel for every process of the unit whatever happens to
   the nft table (`nftables.service` starts with `flush ruleset`, and the unit that loads the guard is restarted with it, but
   a flush in between must not open the LAN). They allow the Qdrant and resolver addresses and deny the private ranges.

Not covered, on purpose, and in [Known risks](#known-risks): the public Internet is open on every port, as it is for a hosted
runner. An allowlist by host name needs a filtering proxy; the nft table cannot follow CDN addresses.

### Proof

`scripts/runner/selftest-network.sh` needs no root. It builds a model of the situation in a throw-away user namespace (a host
with live services, a LAN with a Qdrant address, a resolver, another machine, a gateway and one public address), loads the real
`guard.sh` ruleset and starts the probes exactly as the unit does (`pasta`, no capability, an unprivileged uid), without the
guard first (to show that the probes can reach the LAN) and then with it:

```
== with the guard
  PASS  own-server               reachable
  PASS  qdrant-6333              reachable
  PASS  qdrant-443               blocked
  PASS  qdrant-22                blocked
  PASS  lan-host-80              blocked
  PASS  lan-host-22              blocked
  PASS  dns-53                   reachable
  PASS  dns-80                   blocked
  PASS  internet-80              reachable
  PASS  live-service-8020            blocked
  PASS  live-service-8090     blocked
  PASS  live-service-8091          blocked
  PASS  live-high-port-34333     blocked
  PASS  host-lan-address-9100    blocked
  PASS  gateway-80               blocked
  PASS  docker-bridge-80         blocked
  PASS  ipv6-internet            blocked
  PASS  another uid of the host still reaches the LAN (the guard is keyed on the runner's uid)
  PASS  guard.sh down removes the table and check then fails
selftest-network.sh: all probes behave as the policy says
```

It ran green in 5 consecutive runs on pcgio after its probes were made tolerant of a slow first connection through `pasta` on a
loaded machine (a probe that must be reachable is tried again; one that must be blocked never is, so a leak cannot be retried away). It proves the rules and the way `pasta` carries a job's traffic. It cannot prove the systemd side
(`IPAddressDeny`, the sandbox) or the real LAN; that is the job of `check-runner.sh`.

`scripts/runner/check-runner.sh` runs on the installed runner, with the sandbox, the user and the network of a job
(`aximem-ci-check.service`). The installer runs it at the end; the maintainer can run it any time with `sudo scripts/runner/check-runner.sh`,
and add machines that must stay unreachable with `--lan-host HOST[:PORT]` (the host of a secrets manager, the database nodes). It lists the
TCP listeners of the PC at that moment (with `ss`), so every live service, known or not, is tried:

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
  ... one line for each of the listeners of the PC ...
PASS  NN listeners of this PC were taken from /run/aximem-ci/targets and tried
PASS  gateway: 192.168.77.254:22 is refused
PASS  resolver (only port 53 is open): 192.168.77.230:80 is refused
PASS  this PC's LAN address: 192.168.77.10:22 is refused
PASS  Qdrant address (only its port is open): 192.168.77.212:443 is refused
PASS  LAN host: secrets.example.lan:443 is refused
check-runner.sh: the runner reaches what it needs and nothing else
```

This block is what to expect on pcgio (the lines for the real machine, not a capture: the runner is not installed yet). The
same script, run in the model world of the self-test, passes; its output is part of the self-test's.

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

**Since the jobs run on a node of their own (above), they no longer use this key**; the installer still takes it, the unit still
opens its port, and the file below is still read by the runner service, so the key is still in the environment of a job until a
later install leaves it out (the first hardening below). What follows describes that state.

The runner's service had the settings `AXIMEM_TEST_QDRANT_URL` and `AXIMEM_TEST_QDRANT_API_KEY`. The repository holds no secret, by policy, so the key is
**not** a GitHub secret. It lives in `/etc/aximem-ci/runner.env` (mode `0640`, `root:aximem-ci`), the `EnvironmentFile` of the
unit. The installer copies the two values from a file the maintainer names (`--qdrant-env-file`, for example the `.env` of a clone); it
reads the file with `grep`, never sources it, and never prints the key. A second run keeps the installed file.

What it means, in plain words: **the key is the cluster key.** It opens every collection of the cluster, including the live
`aximem_memories*` of this PC and the other projects' data. A job on the runner can read it (it is in the job's environment) and
could delete collections or send it to any public host. That is why the triggers above are limited to people who can already
write to the repository, why a Dependabot update waits for the maintainer's label, and why the Qdrant side has the backups it has
(the live Aximem service has its own backup timer and export).

Hardening to do next, in this order:

1. **A key that cannot hurt.** Qdrant 1.20 supports JWT tokens with collection-level access. A token limited to collections of the
   test prefix (read the Qdrant documentation for whether it takes a prefix or a list of names) and valid for a limited time
   turns "a malicious job can delete the memory" into "a malicious job can delete test collections". If the cluster's
   authorisation cannot express that, a separate small Qdrant node for tests does the same. This is the real fix; the rest is
   containment.
2. Rotate the cluster key when the runner is first installed and whenever a job of unknown trust ran (below).
3. An egress allowlist by host name (a filtering proxy), so that a job cannot send the key anywhere but GitHub, the indexes and Qdrant.

## GPU sharing

The card is shared with the live Aximem service (about 2.7 GiB), a local model server and other test runs: on 2026-12-09
it had 1.6 GiB free during a session. Every job starts with `scripts/runner/preflight.py`: it needs 6 GiB free
(`AXIMEM_CI_MIN_FREE_VRAM_MIB`; one pytest process with the real models holds about 4.5 GiB), waits up to ten minutes
(`AXIMEM_CI_GPU_WAIT_SECONDS`) for it, and then fails with the cause, naming the processes that hold the memory when it can see
them, and with the Qdrant node's answer: 200, or "refuses the key" or "cannot be reached". A job cannot be stopped from taking the
rest of the VRAM once it runs; the host memory limit above protects the PC, and the live service keeps what it already holds.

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
On pcgio on 2026-12-09 it reported that all of them are met (systemd, `passt`, `nft`, the NVIDIA devices and `/dev/net/tun`,
unprivileged user namespaces, a resolver outside loopback, the Qdrant name resolving to `192.168.77.212`, 40 GiB free).

What it does, in order:

1. Checks the preconditions and lists every missing one at once (nothing is changed before that).
2. Creates the group and the user `aximem-ci` (system, `/usr/sbin/nologin`, password locked). An existing user in a privileged
   group (`docker`, `sudo`, `adm`, ...) or with a login shell is refused.
3. Makes `/var/lib/aximem-ci` (0750) and the directories of the runner, the caches and the home, `/etc/aximem-ci` and
   `/usr/local/libexec/aximem-ci`.
4. Downloads the pinned runner release, checks its SHA-256 and unpacks it; writes the manifest that `job-started.sh` uses.
5. Installs the helper scripts (root-owned, not writable by the runner), `net.conf` and `runner.env`.
6. Writes the four units (`aximem-ci-guard`, `-runner`, `-register`, `-check`), runs `systemd-analyze verify` on them, enables the
   guard, registers the runner (`--disableupdate`, label `gpu`), enables the runner, and runs `check-runner.sh`.

Every file it replaces is copied first to `/var/backups/aximem-ci/<run>/files/...`, with a manifest. It is safe to run again: a
file that did not change is left alone (`unchanged`), a second run with a new token and `--reregister` replaces the registration.
`install-runner.sh rollback` undoes the last run (`--all`: every run), `install-runner.sh status` says what is installed.

The preconditions it refuses on (so the maintainer is not surprised): a missing tool, no NVIDIA device, user namespaces disabled or
restricted by AppArmor, a resolver on loopback, a Qdrant URL that is not `https` or does not resolve, less than 40 GiB free, a
state directory under `/home`, `/media` or `/mnt` (the unit hides them), a bad checksum.

## Required checks

Prepared, not applied yet. Once the runner has made its first green run, the two checks become required on `staging` and `main` and stay out of `dev`, so
that an offline runner cannot freeze every pull request (a required check that never reports leaves a pull request pending
forever). Rulesets of the repository, read 2026-12-09: `dev branch` 29096231, `staging branch` 29096230, `main branch` 29096228.
Each has the required checks `lint (py3.14)`, `static (3.14)`, `trivy`, `smoke-test`, `analyze (python)`, `analyze (actions)`. The
change adds two contexts to the two rulesets and nothing else:

```bash
for id in 29096230 29096228; do   # staging, main
  gh api "repos/Axiumine/aximem/rulesets/$id" \
    | jq '{name, target, enforcement, conditions, bypass_actors,
           rules: (.rules | map({type} + (if .parameters then {parameters: .parameters} else {} end)
                 | if .type == "required_status_checks"
                   then .parameters.required_status_checks += [{"context": "gpu gates (tests, coverage, memory)"},
                                                              {"context": "gpu mutation (changed modules)"}]
                   else . end))}' \
    | gh api -X PUT "repos/Axiumine/aximem/rulesets/$id" --input -
done
```

The `jq` part was run against the live ruleset without the `PUT`: it yields the eight contexts above and keeps the five rules.
To take them out again (for example while the runner is offline), the same loop with the two contexts filtered out:

```bash
for id in 29096230 29096228; do
  gh api "repos/Axiumine/aximem/rulesets/$id" \
    | jq '{name, target, enforcement, conditions, bypass_actors,
           rules: (.rules | map({type} + (if .parameters then {parameters: .parameters} else {} end)
                 | if .type == "required_status_checks"
                   then .parameters.required_status_checks |= map(select(.context | startswith("gpu ") | not))
                   else . end))}' \
    | gh api -X PUT "repos/Axiumine/aximem/rulesets/$id" --input -
done
```

The rulesets of `staging` and `main` have `strict_required_status_checks_policy: false` and allow the merge commit only (plan
B.2b, 2026-12-12); `dev` keeps `true`, because feature pull requests compete there. A promotion merge commit exists only on its
target, so with `true` the next promotion would always be out of date; with `false` the GPU run is of the head of the
promotion pull request (the whole of `dev`, or of `staging`), and the base differs from it only by the merge commits of the
earlier promotions. The check names are held by `test_gpu_ci_workflow.py`: renaming a job fails the test, because it would
silently unrequire the check.

## Runbook

**Turn it off, now.** One command, and nothing else of the PC changes:

```bash
sudo systemctl disable --now aximem-ci-runner
```

The runner goes offline at GitHub; a job that is running is killed; queued jobs wait. The guard table stays loaded (it only
restricts the runner user). To stop new runs without touching the PC, `gh workflow disable gpu-ci.yml`. To remove everything:
`sudo scripts/runner/install-runner.sh rollback --all --purge` (then delete the runner at GitHub if it is still listed:
`gh api -X DELETE repos/Axiumine/aximem/actions/runners/<id>`; `gh api repos/Axiumine/aximem/actions/runners` lists the ids).
While it is off, the manual `stage promotion` is the way to promote, and the two checks must not be required.

**The runner shows offline.** `systemctl status aximem-ci-runner`, then `journalctl -u aximem-ci-runner -e`. Common causes: the guard
table was flushed (`systemctl restart aximem-ci-guard aximem-ci-runner`; `nft list table inet aximem_ci_guard` shows the counters);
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
(`rollback --purge`, then install again), and read `journalctl -u aximem-ci-runner` and `nft list table inet aximem_ci_guard` (the
counters show what the guard stopped).

**The PC's firewall is flushed.** `systemctl restart nftables` flushes every table; the guard unit is `PartOf` it and loads the
table again. The unit-level `IPAddressDeny` keeps the LAN closed meanwhile.

## Known risks

Written down so that nobody has to guess what is accepted:

* **The Qdrant key is the cluster key and a job sees it.** A malicious job, or a compromised dependency that a pull request pulls
  in, could delete or read any collection of the cluster, and send the key to any public host. Mitigations are the trigger rules,
  the label for Dependabot, the backups, and the key rotation in the runbook. The fix is a scoped key (above).
* **People with write access are trusted.** They can change `gpu-ci.yml` in a pull request and run the change. A compromised
  account of a writer is a compromised runner. Two-factor authentication is required in the organisation.
* **The public Internet is open to jobs.** Like a hosted runner, with the difference that the key is in the environment.
* **It is not a virtual machine.** A job runs on the PC's kernel with unprivileged user namespaces enabled (this host's default);
  a kernel exploit from a job would be a local exploit on the PC. The unit removes what it can; a microVM would remove the class.
* **A job can use all of the VRAM.** The preflight is a courtesy at the start, not a limit. The live service keeps what it holds,
  but a job can make a later allocation of the live service fail.
* **The tripwire is not a wall.** A job can leave changed runner files behind; the next job fails on the manifest, but the worker
  that checks it could itself have been replaced. The assumption is that a malicious job already had the key; the response is the
  runbook above, not the manifest.
* **Nothing here was run as root.** The units, the user and the real LAN could not be exercised by the session that wrote this.
  What was proved without root: every rule and every probe in a model world with the real `nft` and `pasta`
  (`selftest-network.sh`); the installer with all its files, modes, backup, rollback and secret handling in a scratch root; the
  hooks and the preflight; `systemd-analyze security` and `verify` on the rendered units (only "file does not exist" for the
  scratch root). The first install on the PC is the first run of the units: the installer runs `check-runner.sh` at the end and
  stops the runner from being relied on when it fails, and the first `check-runner.sh` output is the proof to read.
