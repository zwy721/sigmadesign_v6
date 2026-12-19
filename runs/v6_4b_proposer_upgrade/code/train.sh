#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$R/tmp/job.lock"
flock -n 9
test ! -e "$R/ERROR.json"
test ! -e "$R/logs/train.exit"
test ! -e "$R/CONFIG.json"
test ! -e "$R/UNIT_TESTS.json"
test -s "$R/WITNESS_UPGRADE_TESTS.json"
test -s "$R/CACHE_AUDIT.json"
(cd "$R"; sha256sum --quiet -c TRAIN_CODE.sha256)
rc=0
"$PY" -B -u "$R/code/recipe_b.py" >"$R/logs/streams.log" 2>&1 || rc=$?
if ((rc==0)); then
    (cd "$R"; sha256sum --quiet -c TRAIN_CODE.sha256)
    "$PY" -B -u "$R/code/train_b.py" >"$R/logs/train.log" 2>&1 || rc=$?
fi
echo "$rc" > "$R/logs/train.exit"
nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/train_released.txt"
exit "$rc"
