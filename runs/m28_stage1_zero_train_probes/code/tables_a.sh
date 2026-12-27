#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export PYTHONPATH="$R/code:$R/../m27_pb428_diag_5min/code:$R/../m26_pb428_docking_bench/code:$H/code:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT"
"$PY" -Bu code/tables_a.py
