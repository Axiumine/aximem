#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

set -euo pipefail

# Name the release before the one that release.yml is building, and hand its commit to the later steps of the job.
#
#   previous-release.sh VARIABLE   append VARIABLE=<commit of the previous release> to $GITHUB_ENV
#
# The jobs gpu-model-matrix (MODEL_MATRIX_BASE) and gpu-mutation (MUTATION_BASE) compare the code of the release with the code of
# the one before it, so both call this script. For a pushed tag the previous release is the release tag below it in version order;
# for a run by hand (a dry run of main) it is the latest release tag. Only tags of the form vX.Y.Z are releases: a release
# candidate (v1.2.0rc1) is not. With no earlier release (the first release) the variable stays unset and the gate that reads it
# does what it does without a base. Needs the tags, so the checkout takes the whole history (fetch-depth: 0).
#
# Reads GITHUB_REF_TYPE and GITHUB_REF_NAME (the ref that started the run) and GITHUB_ENV (the file of the job's variables).

variable="${1:-}"
if [[ ! "${variable}" =~ ^[A-Z][A-Z0-9_]*$ ]]; then
  echo "usage: previous-release.sh VARIABLE (capital letters, digits and _)" >&2
  exit 2
fi

releases="$(git tag --list 'v*.*.*' | { grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' || true; } | sort -V)"
if [[ "${GITHUB_REF_TYPE}" == tag ]]; then
  previous="$(printf '%s\n' "${releases}" | awk -v current="${GITHUB_REF_NAME}" '$0 == current { print last; exit } { last = $0 }')"
else
  previous="$(printf '%s\n' "${releases}" | tail -n 1)"
fi

if [[ -n "${previous}" ]]; then
  echo "${variable}=$(git rev-parse "refs/tags/${previous}^{commit}")" >> "${GITHUB_ENV}"
  echo "${variable}: the release before this one is ${previous}"
else
  echo "no earlier release tag: ${variable} stays unset and the gate keeps its own base"
fi
