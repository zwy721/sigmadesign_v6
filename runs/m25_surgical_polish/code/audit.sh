#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
test ! -e STOP.json
tmux -S "$PWD/.work/tmux.sock" new-session -d -s m25_audit -c "$PWD" 'source code/env.sh; "$PY" -B -u code/audit_m2.py >>logs/audit.log 2>&1'
