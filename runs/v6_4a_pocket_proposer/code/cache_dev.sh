#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu.lock"
flock -n 9
test ! -e "$R/ERROR.json"
test ! -e "$R/CACHE_development.json"
rc=0
"$PY" -B -u "$R/code/cache4.py" development >>"$R/logs/cache_development.log" 2>&1 || rc=$?
nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after_cache_dev.csv"
echo "$rc" >"$R/logs/cache_dev.exit"
exit "$rc"
