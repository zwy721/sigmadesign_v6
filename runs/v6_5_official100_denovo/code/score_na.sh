#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -z "$CUDA_VISIBLE_DEVICES"
test -e "$R/GENERATION_DONE.json"
test -e "$R/incident_03/ERROR.json"
test ! -e "$R/ERROR.json"
test ! -e "$R/logs/scoring_na.log"
exec 8>"$R/tmp/score.lock"
flock -n 8
sha256sum --quiet -c "$R/STAGE2_CODE.sha256" "$R/SCORE_NA_CODE.sha256"
export TMPDIR="$BIG/tmp" MPLCONFIGDIR="$BIG/tmp/mpl" XDG_CACHE_HOME="$BIG/tmp/xdg" TORCH_HOME="$BIG/tmp/torch"
export NUMBA_CACHE_DIR="$BIG/tmp/numba" SIGMADOCK_CACHE="$BIG/tmp/igso_cache"
exec "$PY" -B -u "$R/code/rescore5.py" > "$R/logs/scoring_na.log" 2>&1
