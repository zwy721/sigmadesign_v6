#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s CONFIG.json
test -s GATE0_M25.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m25_evaluate -c "$PWD" 'bash code/test_run.sh >>logs/evaluate.log 2>&1'
