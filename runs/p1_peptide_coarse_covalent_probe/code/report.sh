#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p1.lock"
flock -n 9
"$PY" -B -u code/check_loss.py 2>&1 | tee logs/check_loss.log
"$PY" -B -u code/verify_release.py 2>&1 | tee logs/verify.log
