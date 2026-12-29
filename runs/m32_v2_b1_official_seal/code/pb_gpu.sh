#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test ! -e GENERATION_LOCK.json
test -s PB_INPUTS.json
tmux new-session -d -s m32_pb308 -c "$R" "bash code/pb/run.sh"
