#!/bin/bash
# One-way progression. Acquire the same job lock only after training exits.
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$R/tmp/job.lock"
flock 9
test "$(cat "$R/logs/train.exit")" = 0
test ! -e "$R/ERROR.json"
test ! -e "$R/FINAL_SELECTION_V6_4B.json"
test ! -e "$BIG"
test -s "$R/TRAINING_RESULTS.json"
checked_stage() {
    local stage="$1" module="$2" rc=0
    shift 2
    test ! -e "$R/logs/$stage.exit"
    test ! -e "$R/ERROR.json"
    (cd "$R" && sha256sum --quiet -c TRAIN_CODE.sha256 && sha256sum --quiet -c EVAL_CODE.sha256)
    if [[ "$stage" != offline ]]; then
        (cd "$R" && sha256sum --quiet -c FINAL_SELECTION_V6_4B.sha256)
    fi
    "$PY" -B -u "$R/code/$module.py" "$@" >"$R/logs/$stage.log" 2>&1 || rc=$?
    echo "$rc" >"$R/logs/$stage.exit"
    if [[ "$stage" == offline || "$stage" == denovo4 ]]; then
        nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader >"$R/tmp/after_$stage.csv"
    fi
    return "$rc"
}
checked_stage offline offline_b
checked_stage release release_b
checked_stage denovo4 generate_b
checked_stage quality4 post_b quality
checked_stage score4 post_b score
