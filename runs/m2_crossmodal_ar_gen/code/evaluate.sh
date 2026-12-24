#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s GATE0_M2.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m2_eval -c "$PWD" 'bash code/blind.sh >>logs/finish.log 2>&1'
