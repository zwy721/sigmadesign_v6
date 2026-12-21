#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p0.lock"
flock -n 9
"$PY" -B -u code/finish.py 2>&1 | tee logs/finish.log
