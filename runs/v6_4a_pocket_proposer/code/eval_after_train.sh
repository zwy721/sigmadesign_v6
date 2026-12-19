#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu.lock"
# A single project lock is held for the lifetime of the already launched training job.
flock 9
test ! -e "$R/ERROR.json"
test ! -e "$R/FINAL_SELECTION.json"
test ! -e "$BIG/test_dev"
test "$(cat "$R/logs/train4.exit")" = 0
test -s "$R/TRAINING_RESULTS.json"
run_eval() {
    local label=$1 program=$2 rc=0
    shift 2
    test ! -e "$R/logs/$label.exit"
    test ! -e "$R/ERROR.json"
    (cd "$R" && sha256sum --quiet -c EVAL_CODE.sha256 && sha256sum --quiet -c ARTIFACTS_STAGE0.sha256)
    if test "$label" != offline4; then (cd "$R" && sha256sum --quiet -c FINAL_SELECTION.sha256); fi
    "$PY" -B -u "$R/code/$program.py" "$@" >>"$R/logs/$label.log" 2>&1 || rc=$?
    nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after_${label}.csv"
    echo "$rc" > "$R/logs/$label.exit"
    return "$rc"
}
run_eval offline4 offline4
run_eval cache_test cache4 test_dev
run_eval release4 release4
run_eval denovo4 generate4
