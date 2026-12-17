# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

# scripts/lib/project.sh — the per-repository settings of scripts/release.sh. Sourced, never executed.
# shellcheck shell=bash disable=SC2034 # every variable is read by the scripts that source this file
#
#   source "$(dirname "${BASH_SOURCE[0]}")/lib/project.sh"

PKG="aximem" # dist name (PEP 503)

# The git remote that holds the repository's `main`, the one long-lived branch: releases are cut and tagged there.
RELEASE_REMOTE="${RELEASE_REMOTE:-axiumine}"
RELEASE_BRANCH="main"
