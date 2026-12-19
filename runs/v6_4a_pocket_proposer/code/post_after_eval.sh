#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# Only CPU postprocessing. Never load a test reference prior to all 360 final statuses.
while ! test -f "$R/logs/denovo4.exit"; do
    test ! -e "$R/ERROR.json" || exit 1
    sleep 20
done
test "$(cat "$R/logs/denovo4.exit")" = 0
test ! -e "$R/ERROR.json"
test -f "$R/FROZEN_AFTER.json"
test ! -e "$R/DENOVO_30_RESULTS.json"
test ! -e "$BIG/scoring"
cd "$R"
sha256sum --quiet -c POST_CODE.sha256
sha256sum --quiet -c EVAL_CODE.sha256
sha256sum --quiet -c FINAL_SELECTION.sha256
cd "$V6"
for name in quality4 score4; do
    test ! -e "$R/logs/$name.exit"
    test ! -e "$R/ERROR.json"
    rc=0
    "$PY" -B -u "$R/code/$name.py" >>"$R/logs/$name.log" 2>&1 || rc=$?
    echo "$rc" >"$R/logs/$name.exit"
    if test "$rc" != 0; then exit "$rc"; fi
done
