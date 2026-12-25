#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
tmux new-session -d -s m26_download -c "$R" "bash code/fetch.sh >> logs/download.log 2>&1"
