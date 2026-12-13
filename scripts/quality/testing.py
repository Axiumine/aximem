# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Test-driven gates: fast tests, snapshots, coverage, Qdrant cluster e2e, memory, mutation."""

from __future__ import annotations

import json
import os
import shutil
import ssl
import tempfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import changed_functions, core, test_inputs
from .core import (
    SUITES,
    Ctx,
    MissingToolError,
    Skip,
    base_ref,
    check,
    docker_ready,
    git_lines,
    load_dotenv_values,
    run,
    venv_tool,
)

CODE_PREFIXES = ("app/", "tests/", "main.py", "scripts/", "test_harness/", "fuzz/")
PYTEST = ["-q", "-p", "no:cacheprovider"]
# What the tests of tests/architecture read: a commit that stages none of it cannot change their result.
ARCHITECTURE_INPUTS = (
    "app/", "scripts/", "tests/architecture/", ".github/", ".githooks/", "test_harness/docker/",
    "main.py", "pyproject.toml", "uv.lock", "architecture.md", ".python-version", "flake.nix", "tests/integration/",
    # test_licensing_headers.py reads the notice of every source file and the license texts. A staged test of tests/e2e or
    # tests/cluster is not listed, and the reuse gate (always the whole project) sees its missing notice; the form of the
    # notice is checked in the next push.
    "fuzz/", "test_harness/", "REUSE.toml", "LICENSE", "LICENSES/",
)
# What the integration tests read besides code: the documents, the settings example and the release inputs. A docs-only
# commit that breaks one of them would otherwise pass pre-commit and fail first at pre-push.
TEST_INPUTS = ("docs/", "README.md", "CHANGELOG.md", ".env.example", "release-superseded.json", ".github/")
# The cluster suite starts real Qdrant nodes (three, four, and a second three) and waits for replicas to settle; it
# outgrew the half hour every other gate gets
E2E_QDRANT_TIMEOUT_SECONDS = 10800
SUSPICIOUS_RERUN_SECONDS = 3600  # the cap of the single rerun of the mutants whose worker failed
SEEN_EXIT_CODES = (1, 2)  # pytest: tests failed, or the collection of the tests failed
# The integration and end-to-end suites run the real models on a real Qdrant node: 22 to 29 minutes on the maintainer's machine,
# which left the half hour every other gate gets no margin as soon as another job shared the machine
TESTS_TIMEOUT_SECONDS = 10800
# One `mutmut run`, over the functions of app/ that the push changes: 24 h unless MUTATION_TIMEOUT_S
# names another cap, which subprocess can wait at most MUTATION_TIMEOUT_S_MAX for (poll() takes
# milliseconds in a C int)
MUTATION_TIMEOUT_S_DEFAULT = 86400
MUTATION_TIMEOUT_S_MAX = 2147483
# What MUTATION_SCOPE names, with what the gate calls its patterns: the functions of app/ that the
# push changes (the default; mutmut mutates nothing else of a module) or the modules it changes
MUTATION_SCOPES = {"functions": "function patterns", "modules": "module patterns"}
# What `mutmut run` fails with when none of its patterns matches a mutant (a function that mutmut
# leaves alone: a decorated one, an abstract one, one that holds only `pass`)
NO_MUTANT_MATCHES = "Filtered for specific mutants, but nothing matches"
# Every mutmut worker is a pytest process that holds the TensorRT embedder and reranker on the GPU
# (about 1.3 GiB with the default largest batches; tests/gpu_preflight.py budgets 4.5 GiB for a
# larger one); mutmut starts one per CPU unless told otherwise, and a card holds a handful of them
MUTATION_WORKERS = 3
# The exit code that run() reports for a command it stopped at the timeout (the one timeout(1) uses)
TIMED_OUT_EXIT_CODE = 124
# The tests load the models and the TensorRT engines from the data directory of the user (~/.local/share/aximem/models), and a
# mutant that changes a path constant builds another path there: a directory of another name for a model (with the 128 MB
# download and the engine built from it), another fingerprint directory for an engine. The engine cache also prunes every
# fingerprint but its own, so a mutant that changes the fingerprint removes the engine that the next run loads. A mutation
# run therefore gets a data directory of its own (platformdirs reads XDG_DATA_HOME) that holds a mirror of the cache: real
# directories, the files up to SMALL_FILE_BYTES copied (manifests, fingerprints, locks) and the large ones (model.onnx,
# engine.plan) as links, so that a mutant writes and removes in the mirror and the cache of the user stays as it was.
MODELS_DIR = "models"
SMALL_FILE_BYTES = 1 << 20
# Where the coverage data goes ([tool.coverage.run] data_file is ``.coverage-data/.coverage``). The gates that run suites write
# their own data file there, in a directory of their own, so that two of them can run at the same time (a shared file
# would be appended to by both); ``coverage`` combines them into the file the configuration names.
COVERAGE_DIR = ".coverage-data"
COVERAGE_GATES = ("tests", "tests-light", "e2e-qdrant")
# `tests` and `tests-fast` run the suites in two pytest processes at the same time (tests/hardware_markers.py marks each test):
# the tests that hold the GPU or a Qdrant node run one after the other in one process, as before, and the others (the release
# and script tests that wait on bash, git and a fake gh, the settings, documents and gates) run on pytest-xdist workers in a
# process that cannot see the GPU or Docker, so one of them left unmarked by mistake fails there instead of taking VRAM.
HARDWARE_TESTS = "(gpu or qdrant) and not cluster"
LIGHT_TESTS = "not gpu and not qdrant and not cluster"
LIGHT_WORKERS_MAX = 8
NO_HARDWARE_ENV = {"CUDA_VISIBLE_DEVICES": "-1", "DOCKER_HOST": "unix:///nonexistent/aximem-no-docker.sock"}
NO_TESTS_SELECTED_EXIT_CODE = 5
# The Qdrant server of the suites: by default a throwaway single node that tests/qdrant_support.py starts through Docker. A server
# that already runs is used only when both AXIMEM_TEST_QDRANT_URL and AXIMEM_TEST_QDRANT_API_KEY name it (process environment first,
# then the git-ignored .env, never printed and never put on a command line). The cluster suite needs Docker either way.
# What a push has to touch to run the cluster suite: the Qdrant layer, the suite and its support, the Qdrant client and the image
# (the lock), and this gate. The cluster suite adds no line of ``app/`` that the other suites do not cover (measured 2026-12-09:
# ``tests`` + ``tests-light`` alone reach 100%), so leaving it out of a push that touches none of this lowers no coverage.
CLUSTER_INPUTS = (
    "app/repositories/qdrant/", "tests/cluster/", "tests/qdrant_support.py", "tests/qdrant_guard.py", "pyproject.toml", "uv.lock",
    "scripts/quality/testing.py",
)
QDRANT_SETTINGS = ("AXIMEM_TEST_QDRANT_URL", "AXIMEM_TEST_QDRANT_API_KEY")
# httpx trusts the bundle of certifi, not the certificate store of the machine, and the certificate of a server on a private network
# comes from its owner's own authority, which the store holds: an https server is given the store's bundle (SSL_CERT_FILE), and
# verification stays on
CA_BUNDLES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/cert.pem")


def system_ca_bundle() -> str:
    """The CA bundle of the machine, or an empty string when there is none."""
    cafile = ssl.get_default_verify_paths().cafile
    return next((path for path in (cafile, *CA_BUNDLES) if path and Path(path).is_file()), "")


def qdrant_environment() -> dict[str, str]:
    """The variables that point a pytest run at the Qdrant server of the suites; both blank when the suites start their own node.

    The suites of ``tests/integration`` and ``tests/e2e`` (and the budgets of ``memray``, and ``mutation``) run on a real Qdrant
    node: a throwaway one through Docker unless ``AXIMEM_TEST_QDRANT_URL`` and ``AXIMEM_TEST_QDRANT_API_KEY`` name a server that
    already runs. One of the two without the other is a mistake, and the gate fails and says which is missing.
    """
    found = load_dotenv_values(QDRANT_SETTINGS)
    missing = [name for name in QDRANT_SETTINGS if not found.get(name)]
    if len(missing) == len(QDRANT_SETTINGS):
        return dict.fromkeys(QDRANT_SETTINGS, "")  # a throwaway node through Docker
    if missing:
        raise MissingToolError(
            f"{missing[0]} is not set, but the other of the two is: a server that already runs needs both. Set it in the "
            "environment or in the git-ignored .env (a worktree needs its own), or leave both out to get a throwaway node "
            "through Docker.",
        )
    environment = {name: found[name] for name in QDRANT_SETTINGS}
    bundle = system_ca_bundle() if "SSL_CERT_FILE" not in os.environ else ""
    if bundle and environment["AXIMEM_TEST_QDRANT_URL"].startswith("https://"):
        environment["SSL_CERT_FILE"] = bundle
    return environment


def check_tests(argv: list[str], **kwargs: Any) -> tuple[bool, str]:
    """Run a test command without the ``GIT_*`` variables a Git hook exports.

    Tests create temporary repositories; inheriting ``GIT_DIR``/``GIT_INDEX_FILE`` would make their
    git commands act on the repository being committed to.
    """
    return check(argv, scrub_git=True, **kwargs)


def gate_architecture(ctx: Ctx) -> tuple[bool, str]:
    """Import contracts, their rule proofs and the rules of the workflows: no GPU, no Docker, so hosted CI runs it too."""
    if ctx.scoped and not ctx.touches(*ARCHITECTURE_INPUTS):
        raise Skip("no staged file that an architecture rule reads")
    return check_tests([*venv_tool("pytest"), "tests/architecture", *PYTEST])


def gate_snapshots(ctx: Ctx) -> tuple[bool, str]:
    if ctx.scoped and not (ctx.py_changed(CODE_PREFIXES) or ctx.touches("tests/")):  # a snapshot file is no .py
        raise Skip("no code or test changes")
    return check_tests([*venv_tool("pytest"), "-m", "snapshot", *PYTEST], env=qdrant_environment())


def light_workers() -> int:
    """xdist workers for the tests that hold neither the GPU nor Docker: one per core up to ``LIGHT_WORKERS_MAX``."""
    return max(1, min(LIGHT_WORKERS_MAX, os.cpu_count() or 1))


def run_half(argv: list[str], env: dict[str, str], timeout: int, *, allow_empty: bool) -> tuple[bool, str]:
    """One of the two pytest processes of a test gate; a selection that holds no test passes only when ``allow_empty``."""
    code, out = run(argv, env=env, timeout=timeout, scrub_git=True)
    return code == 0 or (allow_empty and code == NO_TESTS_SELECTED_EXIT_CODE), out


def run_in_two_processes(
    targets: list[str], extra: list[str], *, coverage: bool, timeout: int, allow_empty: bool = False,
) -> tuple[bool, str]:
    """Run ``targets`` as two pytest processes at the same time and pass when both pass.

    The tests marked ``gpu`` or ``qdrant`` go to one process on the real GPU and Qdrant, in order, as a single run did
    before. The others go to ``light_workers()`` xdist workers of a process with the GPU and Docker hidden. Every test is in
    exactly one of the two: the expressions are each other's negation. With ``coverage`` each process writes the data file
    of its own (``coverage`` combines them).
    """
    cov = ["--cov", "--cov-branch", "--cov-report=", "--cov-fail-under=0"] if coverage else []
    heavy_argv = [*venv_tool("pytest"), *targets, "-m", HARDWARE_TESTS, *PYTEST, *extra, *cov]
    light_argv = [
        *venv_tool("pytest"), *targets, "-m", LIGHT_TESTS, "-n", str(light_workers()), "--dist", "worksteal",
        *PYTEST, *extra, *cov,
    ]
    heavy_env = {**qdrant_environment(), **(coverage_env("tests") if coverage else {})}
    light_env = {**NO_HARDWARE_ENV, **(coverage_env("tests-light") if coverage else {})}
    with ThreadPoolExecutor(max_workers=2) as pool:
        heavy = pool.submit(run_half, heavy_argv, heavy_env, timeout, allow_empty=allow_empty)
        light = pool.submit(run_half, light_argv, light_env, timeout, allow_empty=allow_empty)
        halves = {"on the GPU and Qdrant, in order": heavy.result(), "without them, on xdist workers": light.result()}
    failed = {name: out for name, (ok, out) in halves.items() if not ok}
    return not failed, "\n".join(f"=== pytest {name} ===\n{out}" for name, out in failed.items())


def gate_tests_fast(ctx: Ctx) -> tuple[bool, str]:
    """``tests/integration`` for staged code or tests; for documents alone, only the test files that read them.

    A commit that stages no Python file and no test but one of ``TEST_INPUTS`` can break only what reads those files
    (``scripts/quality/test_inputs.py`` finds the readers from the source of the tests), so it runs those test files and not
    the other thousands; the push runs the whole suite again, with coverage.
    """
    targets, partial = ["tests/integration"], False
    if ctx.scoped:
        changes_code = ctx.py_changed(CODE_PREFIXES) or ctx.touches("tests/")
        touched = [entry for entry in TEST_INPUTS if ctx.touches(entry)]
        if not (changes_code or touched):
            raise Skip("no code or test changes")
        if not changes_code:
            readers = test_inputs.readers(core.ROOT, touched)
            targets, partial = readers or targets, bool(readers)
    return run_in_two_processes(targets, ["-x"], coverage=False, timeout=TESTS_TIMEOUT_SECONDS, allow_empty=partial)


def coverage_file(gate: str | None = None) -> Path:
    """The coverage data file of a gate of ``COVERAGE_GATES``, or (without a gate) the combined one the configuration names."""
    base = core.ROOT / COVERAGE_DIR
    return base / ".coverage" if gate is None else base / gate / ".coverage"


def coverage_env(gate: str) -> dict[str, str]:
    """The environment that makes a pytest run (and the subprocesses it measures) write its coverage into the file of ``gate``."""
    return {"COVERAGE_FILE": str(coverage_file(gate))}


def document_entries(documents: list[str]) -> list[str]:
    """What ``test_inputs.readers`` looks for: the top directory of a document, or its name at the root."""
    return sorted({f"{name.split('/', 1)[0]}/" if "/" in name else name for name in documents})


def gate_tests(ctx: Ctx) -> tuple[bool, str]:
    """Architecture + integration + end-to-end on a single Qdrant node, collecting branch coverage.

    A change of Markdown files alone (``ctx.docs``) runs only the test files that read them, without coverage.
    """
    if ctx.docs:
        readers = test_inputs.readers(core.ROOT, document_entries(ctx.docs))
        if not readers:
            raise Skip("no test reads the changed documents")
        return run_in_two_processes(readers, [], coverage=False, timeout=TESTS_TIMEOUT_SECONDS, allow_empty=True)
    qdrant_environment()  # fail with the cause before anything is erased or started
    for data in ("tests", "tests-light"):
        run([*venv_tool("coverage"), "erase"], env=coverage_env(data))
    return run_in_two_processes(SUITES, [], coverage=True, timeout=TESTS_TIMEOUT_SECONDS)


def pushed_files() -> list[str]:
    """The files the push adds to the upstream of the branch (the base of ``mutation`` too)."""
    return git_lines("diff", "--name-only", "--diff-filter=ACMRD", f"{base_ref()}...HEAD", strict=True)


def gate_e2e_qdrant(ctx: Ctx) -> tuple[bool, str]:
    """The three-node Qdrant cluster tests (docker): replication, failover, race and fault detectors.

    In a push it runs only when the push touches ``CLUSTER_INPUTS``; ``ONLY=e2e-qdrant`` or ``gate e2e-qdrant`` runs it anyway.
    """
    named = "e2e-qdrant" in os.environ.get("ONLY", "").replace(" ", "").split(",")
    if ctx.stage == "pre-push" and not named and not any(f.startswith(CLUSTER_INPUTS) for f in pushed_files()):
        raise Skip(
            "the push touches no file of the Qdrant layer or of the cluster suite "
            f"({', '.join(CLUSTER_INPUTS)}); ONLY=e2e-qdrant runs it anyway",
        )
    if not docker_ready():
        raise MissingToolError(
            "no Docker daemon answers: the cluster e2e starts three Qdrant nodes and is never skipped "
            "(start Docker, or leave the gate out on purpose with SKIP=e2e-qdrant)",
        )
    env = {**dict.fromkeys(QDRANT_SETTINGS, ""), **coverage_env("e2e-qdrant")}  # its own nodes, never a server that already runs
    run([*venv_tool("coverage"), "erase"], env=env)
    return check_tests(
        [*venv_tool("pytest"), "tests/cluster", "-m", "cluster", *PYTEST,
         "--cov", "--cov-branch", "--cov-report=", "--cov-fail-under=0"],
        env=env,
        timeout=E2E_QDRANT_TIMEOUT_SECONDS,
    )


def coverage_written_since(started: float | None) -> tuple[list[Path], list[str]]:
    """The data files of ``COVERAGE_GATES`` that exist and were written since ``started``, and the gates whose file is older.

    Without a start (a gate run by hand) every file there is counts.
    """
    written = {gate: coverage_file(gate) for gate in COVERAGE_GATES if coverage_file(gate).is_file()}
    old = [gate for gate, path in written.items() if started is not None and path.stat().st_mtime < started]
    return [path for gate, path in written.items() if gate not in old], old


def gate_coverage(ctx: Ctx) -> tuple[bool, str]:
    """Combine the data of ``tests`` and ``e2e-qdrant`` and demand every line and branch.

    In a stage only the data written since the stage began counts: what an earlier run left in a gate's directory belongs
    to other code, and a gate that was left out (``SKIP``) must not be covered by its old data.
    """
    fresh, old = coverage_written_since(ctx.started)
    if not fresh:
        earlier = f" (the data of {', '.join(old)} is from an earlier run and is ignored)" if old else ""
        return False, (
            f"no coverage data from this run{earlier}: `tests` and `e2e-qdrant` write it, so run them first "
            "(a gate left out with SKIP or ONLY leaves coverage nothing to read)"
        )
    env = {"COVERAGE_FILE": str(coverage_file())}
    code, out = run([*venv_tool("coverage"), "combine", "--keep", *map(str, fresh)], env=env)
    if code != 0:
        return False, f"coverage combine failed (exit {code}):\n{out}"
    return check([*venv_tool("coverage"), "report", "--fail-under=100"], env=env)


def gate_memray(_ctx: Ctx) -> tuple[bool, str]:
    if os.name == "nt":
        raise Skip("memray is not available on Windows")
    return check_tests([*venv_tool("pytest"), "tests/e2e", "-m", "memory", "--memray", *PYTEST], env=qdrant_environment())


def mutation_base() -> str:
    """What the push is compared with: ``MUTATION_BASE`` (the runner sets it), else ``base_ref``."""
    return os.environ.get("MUTATION_BASE") or base_ref()


def explicit_targets() -> list[str]:
    """The patterns that ``MUTATION_TARGETS`` names, none when it is unset or blank."""
    return os.environ.get("MUTATION_TARGETS", "").split()


def mutation_scope() -> str:
    """What the targets are: ``MUTATION_TARGETS`` if set, else the functions or the modules."""
    if explicit_targets():
        return "MUTATION_TARGETS"
    scope = os.environ.get("MUTATION_SCOPE") or "functions"
    if scope not in MUTATION_SCOPES:
        raise ValueError(
            f"MUTATION_SCOPE={scope!r} is neither 'functions' nor 'modules' "
            "(unset it for 'functions')",
        )
    return scope


def scope_summary(scope: str, targets: list[str]) -> str:
    """The scope of a run and how many patterns it has, for what the gate says."""
    return f"{len(targets)} {MUTATION_SCOPES.get(scope, 'patterns')} (scope: {scope})"


def changed_modules(ctx: Ctx, base: str) -> list[str]:
    """The ``app/`` files that the run is about: the named ones, else those the push adds."""
    if ctx.scoped:
        return ctx.py_files(("app/",))
    diff = git_lines("diff", "--name-only", "--diff-filter=ACMR", f"{base}...HEAD", strict=True)
    return [f for f in diff if f.startswith("app/") and f.endswith(".py")]


def mutation_targets(ctx: Ctx) -> list[str]:
    """mutmut selects mutants by dotted name pattern; whole-app runs (~33k mutants) are impractical.

    The patterns of ``MUTATION_TARGETS`` win. Otherwise each is a function that the push changes
    (``changed_functions``), or a module that it changes with ``MUTATION_SCOPE=modules``.
    """
    scope = mutation_scope()
    if scope == "MUTATION_TARGETS":
        return explicit_targets()
    base = mutation_base()
    changed = changed_modules(ctx, base)
    if not changed:
        raise Skip("no changed app/ modules; or set MUTATION_TARGETS='app.utils.*'")
    if scope == "modules":
        return [f.removesuffix(".py").replace("/", ".") + ".*" for f in changed]
    patterns = changed_functions.function_patterns(base, changed, whole_if_unchanged=ctx.scoped)
    if not patterns:
        raise Skip(
            f"{len(changed)} changed app/ modules, but no change touches a function in them "
            "(mutmut mutates only functions and methods); MUTATION_SCOPE=modules mutates "
            "whole modules, MUTATION_TARGETS='app.utils.*' others",
        )
    return patterns


def listed_mutants(results: str) -> dict[str, str]:
    """Every ``mutmut results`` line ('<dotted name>: <status>') by mutant name."""
    found: dict[str, str] = {}
    for line in results.splitlines():
        name, sep, status = line.strip().partition(": ")
        if sep:
            found[name] = status.strip()
    return found


def mutant_statuses(results: str, targets: list[str]) -> dict[str, str]:
    """`mutmut results` lines ('<dotted name>: <status>') belonging to the targeted modules."""
    prefixes = tuple(t.removesuffix("*") for t in targets)
    return {name: status for name, status in listed_mutants(results).items() if name.startswith(prefixes)}


def models_dir(data_home: Path | None = None) -> Path:
    """Where Aximem keeps its models and engines: in the data directory of the user, or under ``data_home`` as XDG_DATA_HOME."""
    # Imported here: the trivy job of quality.yml runs the gates with the standard library alone.
    from platformdirs import user_data_dir

    own = Path(user_data_dir("aximem", ensure_exists=False))
    return (own if data_home is None else data_home / own.name) / MODELS_DIR


def mirror_cache(source: Path, target: Path) -> None:
    """Make ``target`` a tree of real directories like ``source``: files up to ``SMALL_FILE_BYTES`` copied, larger ones linked."""
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        mirrored = target / entry.name
        if entry.is_dir():
            mirror_cache(entry, mirrored)
        elif not entry.is_file():
            continue  # a link to nothing
        elif entry.stat().st_size <= SMALL_FILE_BYTES:
            shutil.copy2(entry, mirrored)
        else:
            mirrored.symlink_to(entry)


@contextmanager
def private_data_home() -> Iterator[dict[str, str]]:
    """The environment of a mutation run: a data directory of its own with a mirror of the model cache, removed at the end."""
    cache = models_dir()
    with tempfile.TemporaryDirectory(prefix="aximem-mutation-data-", ignore_cleanup_errors=True) as home:
        if cache.is_dir():
            mirror_cache(cache, models_dir(Path(home)))
        yield {"XDG_DATA_HOME": home}


def mutation_timeout() -> int:
    """Seconds one ``mutmut run`` may take: ``MUTATION_TIMEOUT_S``, else the default; any other value is an error."""
    raw = os.environ.get("MUTATION_TIMEOUT_S")
    if raw is None:
        return MUTATION_TIMEOUT_S_DEFAULT
    digits = raw.lstrip("0")  # int() refuses a string of thousands of digits; one this long is out of range anyway
    if raw.isascii() and raw.isdigit() and 0 < len(digits) <= len(str(MUTATION_TIMEOUT_S_MAX)):
        seconds = int(digits)
        if seconds <= MUTATION_TIMEOUT_S_MAX:
            return seconds
    raise ValueError(
        f"MUTATION_TIMEOUT_S={raw!r} is not a positive whole number of seconds up to {MUTATION_TIMEOUT_S_MAX} "
        f"(unset it for the default of {MUTATION_TIMEOUT_S_DEFAULT} s)",
    )


def output_tail(out: str) -> str:
    """The last 40 lines of what a command printed (a progress bar rewrites its line with a carriage return)."""
    return "\n".join(out.replace("\r", "\n").splitlines()[-40:])


def no_mutant_to_run(scope: str, code: int, out: str) -> bool:
    """Whether a run over the changed functions failed only because mutmut made no mutant of them.

    A module scope or a named pattern that matches nothing is still a failure: that is a mistake.
    """
    return code != 0 and scope == "functions" and NO_MUTANT_MATCHES in out


def gate_mutation(ctx: Ctx) -> tuple[bool, str]:
    tolerated = int(os.environ.get("MUTATION_MAX_SURVIVORS", "0"))
    try:
        timeout = mutation_timeout()
        scope = mutation_scope()
    except ValueError as exc:
        return False, str(exc)
    targets = mutation_targets(ctx)
    summary = scope_summary(scope, targets)
    print(f"mutation: {summary}", flush=True)
    command = [*venv_tool("mutmut"), "run", "--max-children", str(MUTATION_WORKERS), *targets]
    seen: frozenset[str] = frozenset()
    with private_data_home() as sandbox:
        env = {**sandbox, **qdrant_environment()}
        code, out = run(command, timeout=timeout, env=env, scrub_git=True, own_session=True)
        if code == 0:
            rerun_suspicious(targets, env, min(timeout, SUSPICIOUS_RERUN_SECONDS))
            seen = verify_suspicious(targets, env, min(timeout, SUSPICIOUS_RERUN_SECONDS))
    if code == TIMED_OUT_EXIT_CODE:
        return False, (
            f"mutation exceeded {timeout} s over {summary} and was stopped, "
            "with the test workers it started. Raise the cap (MUTATION_TIMEOUT_S, in seconds), name fewer modules "
            "(MUTATION_TARGETS='app.utils.*') or leave the gate out of this push (SKIP=mutation) and say so in the "
            "pull request. mutants/ keeps the mutants already tested, and a rerun continues from them while the code "
            "and the files the tests read stay as they are."
        )
    if no_mutant_to_run(scope, code, out):
        raise Skip(
            f"mutmut makes no mutant of the {len(targets)} functions that the push changes "
            "(decorated, abstract or empty ones)",
        )
    tail = output_tail(out)
    if code != 0 or "failed to collect stats" in out:
        return False, f"mutmut could not run the test suite over {summary} (exit {code}):\n{tail}"
    ok, message = mutation_verdict(targets, tolerated, tail, seen)
    return ok, f"mutation: {summary}\n{message}" if message else ""


def rerun_suspicious(targets: list[str], env: dict[str, str], timeout: int) -> None:
    """Run once more, one at a time, the mutants that mutmut booked "suspicious".

    "Suspicious" is not "the tests did not notice": it is a worker that failed outside the tests (an exception while it
    started, out of GPU memory beside the other jobs of the card). Each one that was rerun alone was killed, on the developer
    machine and on the runner alike, so a transient failure of a worker no longer fails the gate. A mutant that is still
    suspicious, or that survives, stays in the verdict as it was: nothing is tolerated that was not before.
    """
    code, results = run([*venv_tool("mutmut"), "results", "--all", "true"])
    if code != 0:
        return
    names = [name for name, status in mutant_statuses(results, targets).items() if status == "suspicious"]
    if names:
        run([*venv_tool("mutmut"), "run", "--max-children", "1", *names], timeout=timeout, env=env, scrub_git=True, own_session=True)


def function_of(mutant: str) -> str:
    """The function a mutant belongs to, as the statistics of mutmut name it: the mutant without its ``__mutmut_<n>``."""
    return mutant.rsplit("__mutmut_", 1)[0]


def verify_suspicious(targets: list[str], env: dict[str, str], timeout: int) -> frozenset[str]:
    """The mutants that stay "suspicious" after the rerun and that the tests of their function do see.

    A mutant that breaks the import of a module that the tests import (a validator, a function that a test module calls
    while it is collected) ends the pytest run of mutmut with exit code 4, which mutmut cannot tell from a wrong command line:
    it raises, and the mutant is booked "suspicious" every time. The tests do notice it, since they cannot even be collected.
    So each one that is still suspicious is checked once with pytest itself, in the sandbox of mutmut with the mutant switched
    on, over the files of the tests that mutmut mapped to its function (not their ids: an id inside a module that cannot be
    imported ends pytest with exit code 4, a usage error, whatever the mutant did): failed tests (exit code 1) say that it was
    seen, and so does an error of collection (2). Tests that pass, none collected, a timeout and anything else leave the mutant
    suspicious, as before.
    """
    code, results = run([*venv_tool("mutmut"), "results", "--all", "true"])
    if code != 0:
        return frozenset()
    names = [name for name, status in mutant_statuses(results, targets).items() if status == "suspicious"]
    if not names:
        return frozenset()
    try:
        mapped = json.loads((core.ROOT / "mutants" / "mutmut-stats.json").read_text(encoding="utf-8"))["tests_by_mangled_function_name"]
    except (OSError, ValueError, KeyError):
        return frozenset()
    seen = set()
    for name in names:
        files = sorted({test.split("::")[0] for test in mapped.get(function_of(name), [])})
        if not files:
            continue
        verdict, _ = run(
            [*venv_tool("pytest"), *files, "-x", "-q", "-p", "no:cacheprovider"],
            cwd=core.ROOT / "mutants", env={**env, "MUTANT_UNDER_TEST": name}, timeout=timeout, scrub_git=True, own_session=True,
        )
        if verdict in SEEN_EXIT_CODES:
            seen.add(name)
    return frozenset(seen)


def unusable_listing(code: int, results: str) -> str:
    """Why ``mutmut results`` says nothing about the run, or an empty string when its listing can be trusted.

    An error exit, or a listing without a single mutant (mutmut names one '<function>__mutmut_<n>'), is no answer: it must
    not read as "nothing survived".
    """
    shown = output_tail(results) or "(no output)"
    if code != 0:
        return f"mutmut could not list its results (exit {code}):\n{shown}"
    if not any("__mutmut_" in name for name in listed_mutants(results)):
        return f"mutmut listed no mutant at all, so nothing says what the run tested:\n{shown}"
    return ""


def mutation_verdict(targets: list[str], tolerated: int, tail: str, seen: frozenset[str] = frozenset()) -> tuple[bool, str]:
    """What the mutants of the targeted modules say after a run; ``tail`` is the end of the output of that run.

    ``mutmut results`` is asked for every status (``--all true``), so that what the gate drops is the killed mutants
    and nothing else: a mutant that was never tested ("not checked") fails whatever ``tolerated`` says, and every other
    status that is not "killed" (survived, timeout, no tests, suspicious, skipped, segfault, caught by type check,
    interrupted) is a survivor, except a "suspicious" mutant that ``seen`` names (``verify_suspicious``).
    """
    code, results = run([*venv_tool("mutmut"), "results", "--all", "true"])
    if problem := unusable_listing(code, results):
        return False, problem
    statuses = mutant_statuses(results, targets)
    untested = [name for name, status in statuses.items() if status == "not checked"]
    if untested:
        return False, f"{len(untested)} targeted mutants were never tested (first: {untested[0]}):\n{tail}"
    survivors = [f"{name}: {status}" for name, status in statuses.items() if status != "killed" and name not in seen]
    if len(survivors) > tolerated:
        header = f"{len(survivors)} mutants not killed (tolerated {tolerated}):\n"
        return False, header + "\n".join(survivors[:200])
    return True, ""
