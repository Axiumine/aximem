#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Giovanni Manzoni
# SPDX-License-Identifier: AGPL-3.0-only

# release.sh — cut a release (docs/release.md). Both steps start from a clean checkout of the remote main.
#
#   ./scripts/release.sh prepare X.Y.Z   branch release/X.Y.Z, stamp CHANGELOG.md, open the pull request into main
#   ./scripts/release.sh tag X.Y.Z       after the merge: run the local gates, tag main vX.Y.Z and push the tag, which starts
#                                        release.yml
#
# The remote is $RELEASE_REMOTE (scripts/lib/project.sh). Nothing is built or uploaded here: release.yml does that.
#
# Qodana and the three-node cluster suite need Docker, and Qodana a token from the secrets manager: no job of release.yml can
# run them (a hosted runner has no secret, the self-hosted one no Docker). So `tag` runs them here, one after the other and
# cheapest first, before it makes the tag: the first failure stops the script and no tag exists (a tag is never moved or deleted).
# A dry run of release.yml does not cover them.
#
# RELEASE_LOCAL_GATES_CMD is for the integration tests of this script (tests/integration/test_release_script.py) alone: it
# replaces the command that runs a gate (the gate name is its last argument). Nothing else sets it, and a release never skips a gate.

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
# shellcheck source=scripts/lib/project.sh
source scripts/lib/project.sh

die() {
    echo "release.sh: $*" >&2
    exit 1
}

# The notes release.yml will publish: fails when the changelog file $1 has no section of $tag, or an empty one.
require_section() {
    python3 -m scripts.release.notes --changelog "$1" --tag "$tag" --output /dev/null >/dev/null
}

# The gates that no job of release.yml can run, in the order they run: the cheaper one first
LOCAL_GATES=(qodana e2e-qdrant)
# How one of them runs: the command and its arguments, the gate name last
read -r -a gate_command <<<"${RELEASE_LOCAL_GATES_CMD:-uv run python -m scripts.quality gate}"

[[ $# -eq 2 && $1 =~ ^(prepare|tag)$ && $2 =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "usage: release.sh prepare|tag X.Y.Z"
step="$1"
version="$2"
tag="v$version"
main="refs/remotes/$RELEASE_REMOTE/$RELEASE_BRANCH"

git fetch --quiet "$RELEASE_REMOTE" "+refs/heads/$RELEASE_BRANCH:$main"
# The hooks check the working tree, and pre-push refuses a ref that is not the checked-out commit
[[ -z "$(git status --porcelain)" ]] || die "the checkout is not clean"
[[ "$(git rev-parse HEAD)" == "$(git rev-parse "$main")" ]] \
    || die "HEAD is not the tip of $RELEASE_REMOTE/$RELEASE_BRANCH (git switch --detach $RELEASE_REMOTE/$RELEASE_BRANCH)"

if [[ "$step" == tag ]]; then
    require_section CHANGELOG.md
    for gate in "${LOCAL_GATES[@]}"; do
        echo "release.sh: gate $gate (no tag exists yet)"
        "${gate_command[@]}" "$gate" || die "the gate $gate failed: no tag was made"
    done
    git tag --annotate "$tag" --message "$PKG $version" HEAD
    if ! git push "$RELEASE_REMOTE" "refs/tags/$tag"; then
        git tag --delete "$tag"
        die "the tag was not pushed"
    fi
    echo "Pushed $tag: follow the run with 'gh run watch', then approve the environment pypi."
    exit 0
fi

grep -qxF '## [Unreleased]' CHANGELOG.md || die "CHANGELOG.md has no '## [Unreleased]' heading"
! grep -qF "## [$tag]" CHANGELOG.md || die "CHANGELOG.md already has a section [$tag]"
stamped="$(mktemp)"
trap 'rm -f -- "${stamped:?}"' EXIT
awk -v heading="## [$tag] - $(date +%F)" '
    !done && $0 == "## [Unreleased]" { print; print ""; print heading; done = 1; next }
    { print }
' CHANGELOG.md >"$stamped"
require_section "$stamped"

git switch --create "release/$version"
cat "$stamped" >CHANGELOG.md
git commit --message "chore(release): $tag" -- CHANGELOG.md
git push --set-upstream "$RELEASE_REMOTE" "release/$version"
gh pr create --repo "$(git remote get-url "$RELEASE_REMOTE")" --base "$RELEASE_BRANCH" --head "release/$version" \
    --title "chore(release): $tag" \
    --body "Stamps CHANGELOG.md for $tag. After the merge: \`./scripts/release.sh tag $version\`."
