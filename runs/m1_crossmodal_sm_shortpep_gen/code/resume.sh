#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s .work/progress.pt
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m1 -c "$PWD" 'bash code/finish_m1.sh >>logs/continuation.log 2>&1'
