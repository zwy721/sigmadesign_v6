#!/bin/bash
# Fixed protocol. No optimizers or feature extraction. Run once in a fresh evaluation root.
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$R/tmp/job.lock"
flock -n 9
test ! -e "$R/ERROR.json"
test ! -e "$R/STATE.json"
test ! -e "$R/TASKS.jsonl"
test ! -e "$BIG"
stage_run() {
    local phase="$1" program="$2" rc=0
    shift 2
    test ! -e "$R/logs/$phase.exit"
    test ! -e "$R/ERROR.json"
    (cd "$R" && sha256sum --quiet -c RUN_CODE.sha256)
    if [[ "$phase" != preflight ]]; then
        (cd "$R" && sha256sum --quiet -c EVAL_PROTOCOL.sha256)
    fi
    "$PY" -B -u "$R/code/$program.py" "$@" >"$R/logs/$phase.log" 2>&1 || rc=$?
    echo "$rc" >"$R/logs/$phase.exit"
    if [[ "$phase" == denovo4 ]]; then
        nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader >"$R/tmp/released.csv"
    fi
    return "$rc"
}
stage_run preflight fixed_eval
stage_run release references_eval
stage_run denovo4 generate_eval
stage_run quality4 post_eval quality
stage_run score4 post_eval score
