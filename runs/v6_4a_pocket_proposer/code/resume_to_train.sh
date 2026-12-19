#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu.lock"
flock -n 9
test ! -e "$R/ERROR.json"
test ! -e "$R/RESUME_AUDIT.json"
test "$(cat "$R/logs/cache_dev.exit")" = 0
test ! -e "$BIG/smoke_unmapped"
cd "$R/incident_smoke_atommap"
sha256sum -c --quiet ../INCIDENT_ORIGINAL.sha256
cd "$R"
sha256sum -c --quiet RESUME_CODE.sha256
sha256sum -c --quiet SMOKE_CODE.sha256
cd "$V6"
run_stage() {
    local label=$1 program=$2 rc=0
    shift 2
    test ! -e "$R/logs/$label.exit"
    test ! -e "$R/ERROR.json"
    (cd "$R" && sha256sum -c --quiet RESUME_CODE.sha256)
    "$PY" -B -u "$R/code/$program.py" "$@" >>"$R/logs/$label.log" 2>&1 || rc=$?
    nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after_${label}.csv"
    echo "$rc" > "$R/logs/$label.exit"
    return "$rc"
}
run_stage resume4 resume4
run_stage backend_smoke smoke4 run
run_stage gates4 gates4
run_stage train4 train4
