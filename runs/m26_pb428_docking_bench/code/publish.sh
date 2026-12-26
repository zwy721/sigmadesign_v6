#!/bin/bash
# Isolated sparse checkout. The remote tree is never materialized outside this run.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")/.."
R=$PWD
BIG=$R/.work
V6=$(realpath ../..)
mkdir -p "$BIG/logs"
test ! -e STOP.json
test -s FINAL_CHECKS.json
grep -q '^ "passed": true,' FINAL_CHECKS.json
test -s REPORT_PB428_DOCKING_ZH.md
test -s ARTIFACTS.sha256
sha256sum --quiet --strict -c ARTIFACTS.sha256
known="${SIGMADESIGN_GITHUB_HOSTS:-${V6}_github/github_hosts}"
if ! test -r "$known"; then known="$HOME/.ssh/known_hosts"; fi
identity="${SIGMADESIGN_V6_IDENTITY:-$HOME/.ssh/sigmadesign_v6_github_deploy}"
test -r "$known"
test -r "$identity"
ssh-keygen -F github.com -f "$known" >/dev/null
export GIT_TERMINAL_PROMPT=0 GIT_EDITOR=true
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=30 -o IdentitiesOnly=yes -o IdentityAgent=none -o StrictHostKeyChecking=yes -o UserKnownHostsFile='$known' -i '$identity'"
dir=runs/m26_pb428_docking_bench
remote=git@github.com:zwy721/sigmadesign_v6.git
pub=$(mktemp -d "$BIG"/publish.XXXXXXXX)
printf '%s\n' "$pub" >>"$BIG/logs/publish_trees.log"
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
if git cat-file -e "origin/main:$dir/ARTIFACTS.sha256" 2>/dev/null; then
    git show "origin/main:$dir/ARTIFACTS.sha256" | cmp - "$R/ARTIFACTS.sha256"
else
    test -z "$(git ls-tree --name-only origin/main -- "$dir")"
    mkdir -p "$dir"
    while read -r hash file; do
        [[ "$hash" =~ ^[a-f0-9]{64}$ ]]
        case "$file" in
            .gitattributes|.gitignore|REPORT_PB428_DOCKING_ZH.md|PREFLIGHT_PB428.json|SUMMARY_PB428.json|FINAL_CHECKS.json) ;;
            PB428_ARM_SUMMARY.csv|PB428_PER_COMPLEX.csv|PB428_PER_CHECK.csv|PB428_PAIRED_CI.csv|PB428_STRATA.csv) ;;
            code/audit.py|code/bench.py|code/summarize.py|code/start.sh|code/publish.sh) ;;
            *) echo "Unexpected file $file" >&2; exit 1 ;;
        esac
        test ! -L "$R/$file"
        test "$(stat -c %s "$R/$file")" -lt 10000000
        mkdir -p "$dir/$(dirname "$file")"
        cp "$R/$file" "$dir/$file"
    done < "$R/ARTIFACTS.sha256"
    cp "$R/ARTIFACTS.sha256" "$dir/"
    (cd "$dir" && sha256sum --quiet -c ARTIFACTS.sha256)
    for ignored in .work/probe code/example.pt example.sdf example.ckpt; do
        git check-ignore -q -- "$dir/$ignored"
    done
    git add --sparse -- "$dir"
    git diff --cached --name-only | awk -v dir="$dir/" 'index($0,dir)!=1 {bad=1} END {exit bad || !NR}'
    git diff --cached --check
    git commit -q -m "Compare four frozen backbones on PoseBusters v2 docking benchmark"
    for i in 1 2 3 4 5; do
        git pull --rebase origin main
        test -z "$(git status --porcelain)"
        test "$(git rev-list --count origin/main..HEAD)" = 1
        git diff --name-only origin/main HEAD | awk -v dir="$dir/" 'index($0,dir)!=1 {bad=1} END {exit bad || !NR}'
        test "$(git diff --name-only origin/main HEAD | wc -l)" -eq "$(($(wc -l < "$R/ARTIFACTS.sha256")+1))"
        if git push origin HEAD:refs/heads/main; then break; fi
        git fetch --no-tags origin main
        if git merge-base --is-ancestor HEAD origin/main; then break; fi
        sleep 3
    done
fi
git fetch --no-tags origin main
git merge-base --is-ancestor HEAD origin/main
git show "origin/main:$dir/ARTIFACTS.sha256" | cmp - "$R/ARTIFACTS.sha256"
git ls-tree -r --name-only "origin/main:$dir" | LC_ALL=C sort > "$BIG/logs/remote_files.txt"
{ awk '{print $2}' "$R/ARTIFACTS.sha256"; echo ARTIFACTS.sha256; } | LC_ALL=C sort | cmp - "$BIG/logs/remote_files.txt"
while read -r hash file; do
    git show "origin/main:$dir/$file" | cmp - "$R/$file"
done < "$R/ARTIFACTS.sha256"
test -z "$(git status --porcelain)"
git status -sb
git log -1 --format=%H origin/main -- "$dir" | tee "$BIG/PUSHED"
