#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# ACTIONS_RUNNER_HOOK_JOB_COMPLETED of the CI runner: leaves nothing of a job behind for the next one. The caches (uv,
# Hugging Face, the TensorRT engines) stay; the checkout of the repository and the private /tmp of the unit go.
# The runner's own directories (_temp, _actions, _tool, _diag) are not touched: it is still using them.

state="${AXIMEM_CI_STATE:?AXIMEM_CI_STATE is not set}"
work="$state/runner/_work"

if [ -d "$work" ]; then
    for entry in "$work"/*; do
        [ -e "$entry" ] || continue
        case "${entry##*/}" in
            _*) ;;
            *) rm -rf -- "${entry:?}" ;;
        esac
    done
fi
# The /tmp to empty is the unit's private one (PrivateTmp=yes, User=aximem-ci). Run by any other user it is the
# host's shared /tmp, where the find below deletes every file that user has (sockets of running programs included),
# so it empties /tmp only for the CI user. AXIMEM_CI_TMP names another folder to empty instead: the tests use it.
tmp="${AXIMEM_CI_TMP:-}"
if [ -z "$tmp" ] && [ "$(id -un)" = "aximem-ci" ]; then
    tmp=/tmp
fi
if [ -n "$tmp" ] && [ -d "$tmp" ]; then
    find "${tmp:?}" -mindepth 1 -maxdepth 1 -user "$(id -u)" -exec rm -rf -- {} + 2>/dev/null || true
    echo "work directory and $tmp cleaned"
else
    echo "work directory cleaned; /tmp left alone: $(id -un) is not the CI user"
fi
