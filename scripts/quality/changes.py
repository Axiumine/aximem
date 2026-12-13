# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

"""Whether a change holds only Markdown files, for the ``pre-push`` stage and for the workflows.

A change of documents alone cannot alter what the linters, the type checks, the suites of the code, the memory budgets,
CodeQL, Qodana or mutation testing find, so they are left out. What can still tell the difference stays: the licensing
(``reuse``), the secret scan (``trivy``), the architecture tests, the package (README.md is its long description) and the
test files that read a document (``test_inputs.py``). Every doubt (no base, an unknown event, an empty diff) means "not
only Markdown": the whole pipeline then runs.

    python3 -m scripts.quality.changes    # in a workflow step: writes docs_only=true|false to $GITHUB_OUTPUT

Standard library only: the workflows run it before anything is installed.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

from .core import INTEGRATION_BRANCH, PROMOTED_BRANCHES, base_ref, git_lines

MARKDOWN = ".md"


def markdown_only(base: str) -> list[str]:
    """The files changed since ``base`` when every one of them is Markdown; none otherwise, and when git cannot tell."""
    if not base:
        return []
    # --no-renames: a source file renamed to a document is a removed source file
    files = git_lines("diff", "--name-only", "--no-renames", f"{base}...HEAD")
    return files if all(name.endswith(MARKDOWN) for name in files) else []


def pushed_documents() -> list[str]:
    """What ``markdown_only`` says of a push: compared with the same base as ``mutation`` (``base_ref``)."""
    return markdown_only(base_ref())


def event_base(environment: Mapping[str, str]) -> str:
    """What a run of GitHub Actions is compared with, or an empty string when the event does not say.

    A pull request: its base. A push to ``dev``, ``staging`` or ``main``: the commit the branch held before. A push to any
    other branch: ``dev``, so that the whole branch counts and not only its last push (both runs report the same check
    name on the same commit, and a skipped one must not stand in for a full one).
    """
    event = environment.get("GITHUB_EVENT_NAME", "")
    payload_file = environment.get("GITHUB_EVENT_PATH", "")
    if event not in ("pull_request", "push") or not payload_file:
        return ""
    if event == "push" and environment.get("GITHUB_REF_NAME") not in PROMOTED_BRANCHES:
        return f"origin/{INTEGRATION_BRANCH}"
    payload = json.loads(Path(payload_file).read_text(encoding="utf-8"))
    if event == "push":
        return str(payload.get("before", ""))
    return str(payload["pull_request"]["base"]["sha"])


def event_documents(environment: Mapping[str, str]) -> list[str]:
    """What ``markdown_only`` says of the run of GitHub Actions that this environment describes (none outside Actions)."""
    return markdown_only(event_base(environment))


def main() -> int:
    answer = f"docs_only={'true' if event_documents(os.environ) else 'false'}"
    print(answer)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as stream:
            stream.write(answer + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
