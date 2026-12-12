#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# The process that aximem-ci-runner.service starts inside the network namespace of `pasta`: it waits for the network that
# pasta configures, then hands over to the runner. Installed to /usr/local/libexec/aximem-ci/ (root's, not writable by
# the runner user).
#
# Inside the namespace the process is "root" of a user namespace that maps to the runner user (aximem-ci) and holds no
# capability: the unit drops them with `setpriv --bounding-set=-all`. The runner refuses to run as uid 0 unless told
# that this is intended, which is what RUNNER_ALLOW_RUNASROOT is for.

state="${AXIMEM_CI_STATE:?AXIMEM_CI_STATE is not set}"
export RUNNER_ALLOW_RUNASROOT=1

for _ in $(seq 1 50); do
    if [ -n "$(ip -4 route show default 2>/dev/null)" ]; then
        break
    fi
    sleep 0.2
done
if [ -z "$(ip -4 route show default 2>/dev/null)" ]; then
    echo "run-runner.sh: no default route in the namespace: pasta did not configure the network" >&2
    exit 1
fi

if [ ! -e "$state/runner/.runner" ]; then
    echo "run-runner.sh: the runner is not registered (no $state/runner/.runner): run install-runner.sh install" >&2
    exit 78 # EX_CONFIG: the unit does not restart on it
fi

cd "$state/runner"
exec ./run.sh
