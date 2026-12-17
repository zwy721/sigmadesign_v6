#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")/../.."
source ./env.sh
export CUDA_VISIBLE_DEVICES=""
export P="$V6/runs/v6_2b_geom_probe" G="${GEOM_SPLIT:-/data2/$(id -un)/data/geom_split}"
export B="$V6/runs/v6_2a_bare_port_union" O="$V5/experiments/2026-12/16/c0_unseen_official_promotion/run_160847"
export TMPDIR="$P/tmp" MPLCONFIGDIR="$P/tmp/mpl" XDG_CACHE_HOME="$P/tmp" SIGMADOCK_CACHE="$P/tmp/igso_cache"
export PYTHONPATH="$P/code:$V6:$FINAL/patch:$FINAL/code:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT"
mkdir -p "$P/tmp"
function run_probe_stage() {
  "$PY" -B -u "$P/code/$1.py"
}
case "${1:-all}" in
  all) for name in schema cd_counts probe summarize; do run_probe_stage "$name"; done; "$PY" -B "$P/code/verify.py" --metrics-only ;;
  schema|cd_counts|probe|summarize|verify) run_probe_stage "$1" ;;
  *) exit 2 ;;
esac
