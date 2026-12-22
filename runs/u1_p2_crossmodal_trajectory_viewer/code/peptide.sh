#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/pep_env.sh"
unset P2_SECONDARY
exec 9>"$BIG/gpu.lock"
flock -n 9
"$PY" -B -u code/peptide.py 2>&1 | tee -a logs/pep.log
