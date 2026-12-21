#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 8>"$BIG/parallel.lock"
flock -n 8
test ! -e STOP.json
test ! -e GENERATION_LOCK.json
test -s UNIT_TESTS.json
export PANEL=C
"$PY" -B -u code/pool.py 2>&1 | tee -a logs/parallel.log
