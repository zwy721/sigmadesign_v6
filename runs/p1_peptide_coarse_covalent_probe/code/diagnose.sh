#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p1.lock"
flock -n 9
unset P1_SECONDARY
"$PY" -B -u code/execute.py --diagnose-only 2>&1 | tee -a logs/diagnose.log
