#!/bin/bash
# Isolated sparse checkout. The remote tree is never materialized outside this run.
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test -s FINAL_CHECKS.json
"$PY" -B -c 'import json,sys;v=json.load(open("FINAL_CHECKS.json"));sys.exit(v["passed"] is not True or v["decision"] not in ("Go_Seal_B2b","Fallback_Seal_B1") or v["training_steps"] not in (3000,4000))'
test -s REPORT_B2B_INTERFRAG_ZH.md
test -s ARTIFACTS.sha256
sha256sum --quiet -c ARTIFACTS.sha256
known="${SIGMADESIGN_GITHUB_HOSTS:-${V6}_github/github_hosts}"
if ! test -r "$known"; then known="$HOME/.ssh/known_hosts"; fi
identity="${SIGMADESIGN_V6_IDENTITY:-$HOME/.ssh/sigmadesign_v6_github_deploy}"
test -r "$known"
test -r "$identity"
ssh-keygen -F github.com -f "$known" >/dev/null
export GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=30 -o IdentitiesOnly=yes -o IdentityAgent=none -o StrictHostKeyChecking=yes -o UserKnownHostsFile='$known' -i '$identity'"
dir=runs/m31_b2b_interfrag_unified
remote=git@github.com:zwy721/sigmadesign_v6.git
pub=$(mktemp -d "$BIG"/publish.XXXXXXXX)
printf '%s\n' "$pub" >>"$R/logs/publish_trees.log"
git init -q -b main "$pub"
cd "$pub"
git remote add origin "$remote"
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git config user.name SigmaDesign
git config user.email zwy721@users.noreply.github.com
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone "/$dir/"
git fetch --depth=8 --filter=blob:none --no-tags origin main
git checkout -q -B main origin/main
git pull --rebase origin main
test -z "$(git status --porcelain)"
old=85b22f9ea8b086762277a1d536e60e0c94d5aec5
if ! cmp -s "$dir/ARTIFACTS.sha256" "$R/ARTIFACTS.sha256"; then
    test "$(git log -1 --format=%H origin/main -- "$dir")" = "$old"
    test "$(sha256sum "$dir/ARTIFACTS.sha256" | cut -d' ' -f1)" = "29bc98ff1bcb7d00e7a80228ecbc3a67017351292c4dc121d29a2e0bafa03ff3"
    (cd "$dir" && sha256sum --quiet -c ARTIFACTS.sha256)
    # Retire only the superseded failure-only entrypoints in the sparse checkout.
    git rm -q --sparse -- "$dir/code/"{diagnose31.py,diagnostic.sha256,diagnostic.sh,launch_diagnostic.sh,stop31.py}
    while read -r hash file; do
        [[ "$hash" =~ ^[a-f0-9]{64}$ ]]
        [[ "$file" != /* && "$file" != *..* && "$file" != *.pt && "$file" != .work/* && "$file" != logs/* ]]
        [[ "$file" =~ ^(code/[a-z0-9_]+\.(py|sh|sha256)|[A-Z0-9_]+\.(json|csv|md|sha256)|\.gitignore)$ ]]
        test ! -L "$R/$file"
        test "$(stat -c %s "$R/$file")" -lt 1000000
        mkdir -p "$dir/$(dirname "$file")"
        cp "$R/$file" "$dir/$file"
    done < "$R/ARTIFACTS.sha256"
    cp "$R/ARTIFACTS.sha256" "$dir/"
    (cd "$dir" && sha256sum --quiet -c ARTIFACTS.sha256)
    git add --sparse -f -- "$dir"
    git check-ignore -q -- "$dir/.work/progress.pt"
    git check-ignore -q -- "$dir/.work/example.bin"
    git diff --cached --name-only | awk -v dir="$dir/" 'index($0,dir)!=1 {bad=1} END {exit bad || !NR}'
    git diff --cached --check
    git commit -q -m "Complete B-2b differential gate, frozen-backbone training and preregistered decision"
    for i in 1 2 3 4 5; do
        git pull --rebase origin main
        test -z "$(git status --porcelain)"
        test "$(git rev-list --count origin/main..HEAD)" = 1
        git diff --name-only origin/main HEAD | awk -v dir="$dir/" 'index($0,dir)!=1 {bad=1} END {exit bad || !NR}'
        test "$(git ls-files -- "$dir" | wc -l)" -eq "$(($(wc -l < "$R/ARTIFACTS.sha256")+1))"
        if git push origin HEAD:refs/heads/main; then break; fi
        git fetch --no-tags origin main
        if git merge-base --is-ancestor HEAD origin/main; then break; fi
        sleep 3
    done
fi
git fetch --no-tags origin main
git merge-base --is-ancestor HEAD origin/main
git show "origin/main:$dir/ARTIFACTS.sha256" | cmp - "$R/ARTIFACTS.sha256"
test -z "$(git status --porcelain)"
git status -sb
git log -1 --format=%H origin/main -- "$dir" | tee "$BIG/PUSHED"
