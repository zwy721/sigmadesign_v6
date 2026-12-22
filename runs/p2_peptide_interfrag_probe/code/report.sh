#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p2.lock"
flock -n 9
"$PY" -B -u code/validate_p2.py 2>&1 | tee logs/validation.log
