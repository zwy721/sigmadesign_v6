#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")/../.."
source env.sh
export CUDA_VISIBLE_DEVICES=""
export Q="$V6/runs/v6_2b_geom_cache" P="$V6/runs/v6_2b_geom_probe" B="$V6/runs/v6_2a_bare_port_union"
export O="$V5/experiments/2026-12/16/c0_unseen_official_promotion/run_160847"
export G="/data2/$(id -un)/data/geom_split"
export H="${CACHE_ROOT:-/data2/$(id -un)/cache/sigmadesign_v6/v6_2b_geom_cache}"
export PYTHONPATH="$Q/code:$P/code:$V6:$FINAL/patch:$FINAL/code:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT"
export TMPDIR="$Q/tmp" XDG_CACHE_HOME="$Q/tmp" MPLCONFIGDIR="$Q/tmp/mpl" SIGMADOCK_CACHE="$Q/tmp/igso_cache"
mkdir -p "$Q/tmp" "$Q/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "$1" in
  index|scan|expand|audit|cache|stats|validate|full_check|report) stage=$1 ;;
  *) exit 2 ;;
esac
if [[ "$stage" == expand ]]; then "$PY" -B -u "$Q/code/repair.py" > "$Q/logs/repair.log" 2>&1; fi
"$PY" -B -u "$Q/code/$stage.py" > "$Q/logs/$stage.log" 2>&1 || { tail -30 "$Q/logs/$stage.log"; exit 1; }
tail -4 "$Q/logs/$stage.log"
