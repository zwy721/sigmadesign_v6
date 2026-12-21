#!/usr/bin/env bash
# From a clean P0 directory containing just code/ and .gitignore, before gpu.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p0.lock"
flock -n 9
test ! -f OVERFIT_PROBE.json
test ! -f CONFIG.json
"$PY" -B -u code/prepare.py 2>&1 | tee logs/cpu.log
"$PY" -B -u code/register.py 2>&1 | tee logs/register.log
"$PY" -B -u code/integrity.py 2>&1 | tee logs/integrity.log
