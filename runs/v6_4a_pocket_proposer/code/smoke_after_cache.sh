#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu.lock"
# Wait only for the already-running, isolated cache process to close its file lock.
flock 9
test ! -e "$R/ERROR.json"
test ! -e "$R/BACKEND_SMOKE_TEST.json"
test -s "$R/CACHE_development.json"
test "$(cat "$R/logs/cache_dev.exit")" = 0
cd "$R"
sha256sum --quiet -c SMOKE_CODE.sha256
cd "$V6"
rc=0
"$PY" -B -u "$R/code/smoke4.py" run >>"$R/logs/backend_smoke.log" 2>&1 || rc=$?
nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after_smoke.csv"
echo "$rc" > "$R/logs/backend_smoke.exit"
exit "$rc"
