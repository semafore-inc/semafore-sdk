#!/usr/bin/env bash
# Publishes sdk/ from the platform monorepo as the semafore-sdk repository's main branch,
# with its history. Run from anywhere inside the monorepo; rerun to sync later changes
# (the split is deterministic, so each run fast-forwards the SDK repository).
#
#   sdk/scripts/split-repo.sh [remote-url] [branch]
#
# Defaults: git@github.com:semafore-inc/semafore-sdk.git, main. Creates or updates the local
# branch semafore-sdk-split; pushes only when the remote is given or confirmed.
set -euo pipefail

remote=${1:-git@github.com:semafore-inc/semafore-sdk.git}
branch=${2:-main}
root=$(git rev-parse --show-toplevel)
cd "$root"

if [ -n "$(git status --porcelain -- sdk)" ]; then
	echo "sdk/ has uncommitted changes; commit them first" >&2
	exit 1
fi

git subtree split --prefix=sdk -b semafore-sdk-split
echo "semafore-sdk-split is at $(git rev-parse --short semafore-sdk-split)"

if [ $# -eq 0 ]; then
	read -r -p "Push semafore-sdk-split to $remote $branch? [y/N] " answer
	[ "$answer" = "y" ] || { echo "not pushed"; exit 0; }
fi
git push "$remote" "semafore-sdk-split:$branch"
