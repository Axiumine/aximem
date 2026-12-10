#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# Registers or removes the runner. It runs in aximem-ci-register.service, a oneshot unit with the same sandbox and the same
# network namespace as the runner and a life of a few seconds, so that the token exists only in this process tree: the
# installer puts it in a root-only file in /run (a tmpfs) that the unit reads as its environment, and deletes the file when
# the unit has ended. The token reaches config.sh through the environment variable ACTIONS_RUNNER_INPUT_TOKEN, which the
# runner reads and clears, never through the command line.
#
# Environment (from the unit and from the installer's file): AXIMEM_CI_STATE, AXIMEM_CI_TASK (register or remove),
# ACTIONS_RUNNER_INPUT_TOKEN, AXIMEM_CI_REPO_URL, AXIMEM_CI_RUNNER_NAME, AXIMEM_CI_LABELS.

state="${AXIMEM_CI_STATE:?AXIMEM_CI_STATE is not set}"
task="${AXIMEM_CI_TASK:?AXIMEM_CI_TASK is not set}"
: "${ACTIONS_RUNNER_INPUT_TOKEN:?no token}"
export RUNNER_ALLOW_RUNASROOT=1

for _ in $(seq 1 50); do
    if [ -n "$(ip -4 route show default 2>/dev/null)" ]; then
        break
    fi
    sleep 0.2
done

cd "$state/runner"
case "$task" in
    register)
        # --disableupdate: the files are the pinned release, checked against a manifest before every job; upgrading is a
        # decision (a new pinned version), not something the runner does by itself.
        # --no-default-labels is not used: the default labels (self-hosted, Linux, X64) stay, and one label is added.
        ./config.sh --unattended --replace --disableupdate \
            --url "${AXIMEM_CI_REPO_URL:?}" --name "${AXIMEM_CI_RUNNER_NAME:?}" --labels "${AXIMEM_CI_LABELS:?}" --work _work
        ;;
    remove)
        ./config.sh remove
        ;;
    *)
        echo "register.sh: unknown task '$task'" >&2
        exit 2
        ;;
esac
