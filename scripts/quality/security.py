# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Supply-chain, deep-analysis and code-graph gates: trivy, Qodana, GitNexus."""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
from pathlib import Path

from .core import (
    ROOT,
    Ctx,
    MissingToolError,
    Skip,
    base_ref,
    check,
    docker_ready,
    load_dotenv_values,
    run,
)

QODANA_LINTER = "jetbrains/qodana-python:2026.2"
TRIVY_VERSION = "0.75.0"
TRIVY_IMAGE = f"aquasec/trivy:{TRIVY_VERSION}"  # pinned like semgrep and Qodana: a moving tag changes the findings


def trivy_cmd() -> list[str]:
    # A dedicated, user-owned cache: the default one is often root-owned after docker runs.
    cache = Path.home() / ".cache" / "aximem-trivy"
    cache.mkdir(parents=True, exist_ok=True)
    explicit = os.environ.get("TRIVY_BIN")
    found = explicit or shutil.which("trivy") or str(Path.home() / ".local/bin/trivy-bin/trivy")
    if Path(found).exists():
        return [found, "--cache-dir", str(cache)]
    if docker_ready():
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        return [
            "docker", "run", "--rm", *user,
            "-v", f"{ROOT}:/src", "-v", f"{cache}:/cache", "-w", "/src",
            TRIVY_IMAGE, "--cache-dir", "/cache",
        ]
    raise MissingToolError(
        "trivy is not installed (TRIVY_BIN names a binary) and no Docker daemon can run its image: "
        "install trivy or start Docker, or leave the gate out on purpose with SKIP=trivy",
    )


def gate_trivy(_ctx: Ctx) -> tuple[bool, str]:
    return check([*trivy_cmd(), "fs", "--config", "trivy.yaml", "--ignorefile", ".trivyignore", "."])


def gate_qodana(_ctx: Ctx) -> tuple[bool, str]:
    if not shutil.which("qodana"):
        raise MissingToolError("the qodana CLI is not installed: install it, or leave the gate out on purpose with SKIP=qodana")
    secrets = load_dotenv_values(("QODANA_TOKEN",))
    if "QODANA_TOKEN" not in secrets:
        return False, "QODANA_TOKEN is not set (put it in the git-ignored dotenv file or the environment)"
    # Analyse a clean export of HEAD: host virtualenvs and caches mounted into the container
    # leave the Python SDK unresolved and flood the report with false type-hint findings.
    with tempfile.TemporaryDirectory(prefix="qodana-src-") as tmp:
        archive = Path(tmp) / "head.tar"
        code, out = run(["git", "archive", "--format=tar", "-o", str(archive), "HEAD"], timeout=300)
        if code != 0:
            return False, f"could not export HEAD: {out}"
        with tarfile.open(archive) as tar:
            tar.extractall(Path(tmp) / "src", filter="data")
        archive.unlink()
        return check(
            ["qodana", "scan", "--image", QODANA_LINTER, "--project-dir", str(Path(tmp) / "src"),
             "--results-dir", str(ROOT / ".qodana-results"),
             "--cache-dir", str(Path.home() / ".cache" / "qodana")],
            env=secrets,
            timeout=3600,
        )


def gate_gitnexus(ctx: Ctx) -> tuple[bool, str]:
    runner = ROOT / ".gitnexus" / "run.cjs"
    if not runner.exists() or not shutil.which("node"):
        raise Skip("no local GitNexus index (.gitnexus/run.cjs) or node")
    scope = ["--scope", "staged"] if ctx.stage == "pre-commit" else ["--scope", "all"]
    if ctx.stage == "pre-push":
        scope = ["--scope", "compare", "--base-ref", base_ref()]
    out = ""
    for _ in range(2):  # a partial/truncated answer is "unseen", not "clean": retry once
        code, out = run(
            ["node", str(runner), "detect-changes", *scope, "--repo", str(ROOT)], timeout=300,
        )
        if code != 0:
            return False, out
        if "partial" not in out.lower() and "truncated" not in out.lower():
            return True, out
    return False, "GitNexus change analysis stayed partial/truncated:\n" + out
