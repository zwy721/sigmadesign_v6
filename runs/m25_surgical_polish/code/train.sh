#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s SPLIT_AUDIT.json
test ! -e .work/editor_done.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m25_train -c "$PWD" 'bash code/ddp.sh >>logs/train.log 2>&1'
