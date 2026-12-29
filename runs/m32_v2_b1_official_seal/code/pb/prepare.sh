#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export PB_MODE=prep PYTHONPATH="$R/code/pb:$PYTHONPATH"
exec 8>"$BIG/prepare32.lock"
flock -n 8
"$PY" -Bu code/pb/prepare32.py >>logs/prep.log 2>&1
