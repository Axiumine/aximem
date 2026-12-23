# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Gate registry and stage pipelines (cheapest checks first, fail fast)."""

from __future__ import annotations

import os

from . import (
    malware,
    model_matrix,
    package,
    sbom,
    security,
    static,
    testing,
    vex,
    wheel,
)
from .core import GateFn

GATES: dict[str, tuple[GateFn, str]] = {
    "ruff": (static.gate_ruff, "ruff lint"),
    "imports": (static.gate_imports, "import-linter layer contracts"),
    "bandit": (static.gate_bandit, "bandit security lint"),
    "semgrep": (static.gate_semgrep, "semgrep custom (+registry) rules"),
    "shellcheck": (static.gate_shellcheck, "shellcheck over the shell scripts and the Git hooks"),
    "actionlint": (static.gate_actionlint, "actionlint over the workflows, with the pinned shellcheck on their run blocks"),
    "reuse": (
        static.gate_reuse,
        "reuse lint-file: a copyright notice and a license in every file (REUSE.toml for the ones that cannot carry one)",
    ),
    "vulture": (static.gate_vulture, "dead code"),
    "radon-cc": (static.gate_radon_cc, "cyclomatic complexity, no function below B"),
    "radon-mi": (static.gate_radon_mi, "maintainability index, all files grade A"),
    "code-caps": (
        static.gate_code_caps,
        "AST caps: file 500, function 50, class 300, params 4, nesting 4, ratchet against .code-caps-baseline.json",
    ),
    "mypy": (static.gate_mypy, "static typing"),
    "pylint": (static.gate_pylint, "pylint score >= 8/10"),
    "architecture": (testing.gate_architecture, "tests/architecture: import contracts, rule proofs, workflow rules"),
    "snapshots": (testing.gate_snapshots, "syrupy snapshot tests"),
    "tests-fast": (testing.gate_tests_fast, "integration tests"),
    "package": (package.gate_package, "wheel and sdist hold the source only: no model weights, engines or NVIDIA libraries"),
    "wheel": (wheel.gate_wheel, "the built wheel installs on the locked dependencies, starts and resolves"),
    "sbom": (
        sbom.gate_sbom,
        "the SBOM of a release is made from uv.lock, the same twice, and is valid CycloneDX 1.5",
    ),
    "tests": (testing.gate_tests, "architecture + integration + e2e on a Qdrant node, with coverage"),
    "e2e-qdrant": (testing.gate_e2e_qdrant, "three-node Qdrant cluster e2e (docker) with coverage"),
    "coverage": (testing.gate_coverage, "100% line+branch coverage"),
    "memray": (testing.gate_memray, "memory budgets (pytest-memray)"),
    "model-matrix": (
        model_matrix.gate_model_matrix,
        "each listed embedder and reranker against its CPU fp32 reference, each pair end to end",
    ),
    "trivy": (security.gate_trivy, "trivy vuln/secret/misconfig scan"),
    "malware": (malware.gate_malware, "no locked dependency has an OSV MAL- (malicious package) advisory"),
    "vex": (vex.gate_vex, "OpenVEX document is well formed and explains every accepted finding"),
    "qodana": (security.gate_qodana, "Qodana Ultimate Plus (QODANA_TOKEN from Infisical, else the environment or .env)"),
    "mutation": (testing.gate_mutation, "mutmut mutation testing of the app/ functions the push changes"),
}

# The pytest processes (each holds the TensorRT embedder and reranker on the GPU) that a gate starts at once: a gate
# listed here takes the machine-wide GPU lock (gpu_lock.py). tests/integration/test_pre_push_pipeline.py checks each
# against the preflight's budget (tests/gpu_preflight.py) for the 24 GiB card the project documents.
GPU_PROCESSES: dict[str, int] = {
    "snapshots": 1,
    "tests-fast": 1,
    "tests": 1,
    "e2e-qdrant": 1,
    "memray": 1,
    "model-matrix": 1,
    "mutation": testing.MUTATION_WORKERS,
}

# The hooks and the release run gates that need neither a GPU nor Docker, one at a time: the first failure stops the stage.
# The other gates of GATES (snapshots, tests-fast, tests, e2e-qdrant, coverage, memray, model-matrix, qodana, mutation)
# join the pipeline after 1.0.0; until then `gate <name>` runs them.
# The hooks hold only quick gates (about a minute each). semgrep, pylint and the architecture tests take longer: every pull
# request runs them (.github/workflows/ci.yml), and so does the release.
_COMMIT = [
    "ruff", "imports", "bandit", "vulture", "radon-cc", "radon-mi", "code-caps", "shellcheck", "actionlint", "reuse",
]
_PUSH = [*_COMMIT, "mypy"]
# `release` is what release.yml runs before it builds anything.
_RELEASE = [*_COMMIT, "semgrep", "mypy", "pylint", "architecture", "package", "wheel", "sbom", "trivy", "malware", "vex"]

# Groups run in order and a failed group stops the stage; each group holds one gate.
STAGES: dict[str, list[list[str]]] = {
    stage: [[name] for name in names]
    for stage, names in (("pre-commit", _COMMIT), ("pre-push", _PUSH), ("release", _RELEASE))
}


def stage_gates(stage: str) -> str:
    """The gates of a stage, in order, for a message."""
    return ", ".join(name for group in STAGES[stage] for name in group)


def named(variable: str) -> set[str]:
    """The gate names in a comma-separated environment variable (SKIP or ONLY)."""
    return {s for s in os.environ.get(variable, "").replace(" ", "").split(",") if s}


def unknown_names() -> list[str]:
    """Names in SKIP or ONLY that are no gate: a typo there would leave a gate out, or select none, without a word."""
    return sorted((named("SKIP") | named("ONLY")) - set(GATES))


def left_out(name: str) -> str:
    """Why a gate is not selected (SKIP or ONLY), or an empty string when it runs."""
    only = named("ONLY")
    if name in named("SKIP"):
        return "left out by SKIP"
    if only:
        return "" if name in only else "left out by ONLY"
    return ""


def selected(name: str) -> bool:
    return not left_out(name)
