#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# ACTIONS_RUNNER_HOOK_JOB_STARTED of the CI runner: runs before every job, and a failure here fails the job before any of its
# code runs. The unit sets the variable, so a job cannot unset it for the next one.
#
#   1. the files of the runner are the files that were installed (a job runs as the owner of that directory and could
#      otherwise leave a changed runner behind for the next job);
#   2. the disk has room for the caches and the work directory.

state="${AXIMEM_CI_STATE:?AXIMEM_CI_STATE is not set}"
manifest="${AXIMEM_CI_MANIFEST:-/usr/local/libexec/aximem-ci/runner.sha256}"
min_free_gib="${AXIMEM_CI_MIN_FREE_DISK_GIB:-20}"

if [ ! -r "$manifest" ]; then
    echo "job-started.sh: $manifest is missing: the integrity of the runner cannot be checked" >&2
    exit 1
fi
if ! (cd "$state/runner" && sha256sum --quiet --check "$manifest"); then
    echo "job-started.sh: a file of the runner differs from the installed release: refusing the job" >&2
    exit 1
fi

free_gib="$(df --output=avail -BG "$state" | tail -n 1 | tr -dc '0-9')"
if [ "${free_gib:-0}" -lt "$min_free_gib" ]; then
    echo "job-started.sh: only ${free_gib:-0} GiB free under $state, at least $min_free_gib GiB are needed" >&2
    exit 1
fi
echo "runner files verified, ${free_gib} GiB free"
