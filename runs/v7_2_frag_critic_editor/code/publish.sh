#!/bin/bash
# A separate sparse worktree, no path from another experiment is checked out.
set -euo pipefail
source "$(dirname "$0")/env72.sh"
cd "$R"
test ! -f STOP.json
test -s DONE_3.json
sha256sum --quiet -c ARTIFACTS.sha256
export GIT_TERMINAL_PROMPT=0
known="${SIGMADESIGN_GITHUB_HOSTS:-$HOME/.ssh/known_hosts}"
identity="${SIGMADESIGN_V6_IDENTITY:-$HOME/.ssh/sigmadesign_v6_github_deploy}"
test -r "$known" && test -r "$identity" || exit 1
ssh-keygen -F github.com -f "$known" >/dev/null
export GIT_SSH_COMMAND="ssh -o BatchMode=yes -o ConnectTimeout=30 -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile='$known' -i '$identity'"
export GIT_EDITOR=true
dir="runs/v7_2_frag_critic_editor"
remote="git@github.com:zwy721/sigmadesign_v6.git"
pub=$(mktemp -d "$BIG/publish.XXXXXXXX")
git init -q -b main "$pub"
cd "$pub"
git remote add origin "$remote"
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git config user.name "SigmaDesign"
git config user.email "zwy721@users.noreply.github.com"
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone "/$dir/"
attempt_publish() (
    set -eu
    test "$(git remote get-url origin)" = "$remote"
    if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
        git fetch --depth=8 --filter=blob:none --no-tags origin main
        git checkout -q -B main origin/main
    fi
    git fetch origin main && git rebase origin/main || exit 1
    if git cat-file -e "origin/main:$dir/ARTIFACTS.sha256" 2>/dev/null; then
        git show "origin/main:$dir/ARTIFACTS.sha256" | cmp - "$R/ARTIFACTS.sha256"
        exit 0
    fi
    if test "$(git rev-list --count origin/main..HEAD)" = 0; then
        test -z "$(git ls-tree --name-only origin/main -- "$dir")"
        mkdir -p "$dir"
        while read -r h n; do
            case "$n" in
                */../*|../*|/*|*/..|*\\*) exit 2 ;;
                *.json|*.jsonl|*.csv|*.svg|*.md|*.sha256|best_critic_editor.pt|code/*.py|code/*.sh|cases/slot_*/*.sdf) ;;
                *) exit 2 ;;
            esac
            test ! -L "$R/$n"
            install -D -m 0644 "$R/$n" "$dir/$n"
        done < "$R/ARTIFACTS.sha256"
        cp "$R/ARTIFACTS.sha256" "$dir/"
        (cd "$dir" && sha256sum --quiet -c ARTIFACTS.sha256)
        git add --sparse -f -- "$dir"
        git commit -q -m "Add v7-2 fragment critic, terminal editing and paired dev evaluation"
    fi
    test "$(git rev-list --count origin/main..HEAD)" = 1
    git diff --name-only origin/main HEAD | awk -v dir="$dir/" 'index($0,dir)!=1 {bad=1} END {exit bad || !NR}'
    test "$(git diff --name-only origin/main HEAD | wc -l)" -eq "$(($(wc -l < "$R/ARTIFACTS.sha256")+1))"
    git push origin HEAD:refs/heads/main
    git fetch origin main && git merge-base --is-ancestor HEAD origin/main || exit 1
    git show "origin/main:$dir/ARTIFACTS.sha256" | cmp - "$R/ARTIFACTS.sha256"
)
attempts=(0 1 2 3)
# Once the original network retry budget has been used, run the repaired configuration only once.
if test -d "$R/incident_git_config"; then attempts=(0); fi
for i in "${attempts[@]}"; do
    test ! -f "$R/STOP.json"
    set +e
    attempt_publish >"$pub/attempt_$i.log" 2>&1
    result=$?
    set -e
    if test "$result" = 0; then
        git log -1 --format=%H origin/main -- "$dir" >"$BIG/PUSHED"
        printf 'Published %s\n' "$(cat "$BIG/PUSHED")"
        exit 0
    fi
    archive="$R/incident_git_$(date +%s%N)"
    mkdir "$archive"
    cp "$pub/attempt_$i.log" "$archive/failure.log"
    cp "$R/STATE.json" "$R/ARTIFACTS.sha256" "$archive/"
    if test -d .git/rebase-merge || test -d .git/rebase-apply; then git rebase --abort; fi
    if test "$((i+1))" -lt "${#attempts[@]}"; then sleep "$((5 * 2 ** i))"; fi
done
cd "$R"
"$PY" -B -u code/archive72.py pending
