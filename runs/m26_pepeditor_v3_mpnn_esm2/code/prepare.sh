#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test ! -e ESM2_STATUS.json
tmux new-session -d -s m26_cpu -c "$R" "bash code/precompute.sh >>logs/metadata.log 2>&1"
