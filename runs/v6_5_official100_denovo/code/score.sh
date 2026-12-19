#!/bin/bash
# CPU only. Acquire the generation lock only after its owner exits. No polling a script path.
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -z "$CUDA_VISIBLE_DEVICES"
test ! -e "$R/logs/stage2.log"
sha256sum --check --quiet "$R/STAGE2_CODE.sha256"
exec 8>"$R/tmp/score.lock"
flock -n 8
exec 9<"$R/tmp/generation.lock"
flock 9
test -e "$R/GENERATION_DONE.json"
test ! -e "$R/ERROR.json"
sha256sum --check --quiet "$R/STAGE2_CODE.sha256"
export TMPDIR="$BIG/tmp" MPLCONFIGDIR="$BIG/tmp/mpl" XDG_CACHE_HOME="$BIG/tmp/xdg" TORCH_HOME="$BIG/tmp/torch"
export NUMBA_CACHE_DIR="$BIG/tmp/numba" SIGMADOCK_CACHE="$BIG/tmp/igso_cache"
exec "$PY" -B -u "$R/code/score5.py" > "$R/logs/stage2.log" 2>&1
