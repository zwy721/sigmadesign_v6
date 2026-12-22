#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/pep_env.sh"
unset P2_SECONDARY
exec 9>"$BIG/gpu.lock"
flock -w 2400 9
"$PY" -B -u code/single_card.py 2>&1 | tee -a logs/small.log
