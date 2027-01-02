#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/.work"
g="$TMPDIR/publish.git"
ref=../../../sigmadesign_v6_github/repo
url=git@github.com:zwy721/sigmadesign_v6.git
test "$(git -C "$ref" remote get-url origin)" = "$url"
if [[ ! -d "$g" ]]; then
 git init -q --bare "$g"
 git -C "$g" remote add origin "$url"
 git -C "$g" config core.sshCommand "$(git -C "$ref" config core.sshCommand)"
 git -C "$g" config user.name "$(git -C "$ref" config user.name)"
 git -C "$g" config user.email "$(git -C "$ref" config user.email)"
 git -C "$g" config gc.auto 0
 git -C "$g" config remote.origin.promisor true
 git -C "$g" config remote.origin.partialclonefilter tree:0
fi
git -C "$g" fetch --no-tags --depth=1 --filter=tree:0 origin main
git -C "$g" rev-parse FETCH_HEAD
git -C "$g" ls-tree FETCH_HEAD -- runs
git -C "$g" ls-tree FETCH_HEAD:runs -- v3_s1a_four_lever_physics_probe
# Old Git versions may try to fetch unrelated objects during local tree assembly.
git -C "$g" config --unset-all remote.origin.partialclonefilter || test "$?" -eq 5
git -C "$g" config --unset-all remote.origin.promisor || test "$?" -eq 5
