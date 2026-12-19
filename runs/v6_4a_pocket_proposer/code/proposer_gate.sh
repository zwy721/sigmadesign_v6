#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu.lock"
flock -n 9
test ! -e "$R/ERROR.json"
test ! -e "$R/logs/gates4.exit"
test "$(cat "$R/logs/backend_smoke.exit")" = 0
cd "$R"
sha256sum --quiet -c GATES_CODE.sha256
cd "$V6"
rc=0
"$PY" -B -u "$R/code/gates4.py" >>"$R/logs/gates4.log" 2>&1 || rc=$?
nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after_gates.csv"
echo "$rc" > "$R/logs/gates4.exit"
exit "$rc"
