#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test ! -e GENERATION_LOCK.json
unset PANEL M25_WORKER GATE_ONLY TEST_ARM
# The attached command has one fixed entry point. No inherited CUDA device list.
tmux new-session -d -s m2_smonly_seal -c "$R" "bash code/seal/generate.sh"
