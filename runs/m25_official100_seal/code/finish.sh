#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
tmux new-session -d -s m25_seal100_summary -c "$R" "bash code/finalize.sh"
