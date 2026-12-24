#!/bin/bash
set -euo pipefail
test "$#" = 0
cd "$(dirname "$0")/.."
test ! -e STOP.json
test -s CONFIG.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m25_report -c "$PWD" 'bash code/finish.sh >>logs/report.log 2>&1'
