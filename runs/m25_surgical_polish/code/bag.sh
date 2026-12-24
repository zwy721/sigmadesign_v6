#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s GATE0_M25.json
test ! -e VAL_BAG.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m25_bag -c "$PWD" 'bash code/bag_run.sh >>logs/bag.log 2>&1'
