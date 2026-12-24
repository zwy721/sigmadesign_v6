#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s SPLIT_AUDIT.json
test ! -e .work/warm_done.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m2_warm -c "$PWD" 'bash code/ddp.sh >>logs/warm.log 2>&1'
