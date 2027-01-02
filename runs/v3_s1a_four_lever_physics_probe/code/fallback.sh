#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -f .work/base_done.json
test -f .work/deco_done.json
exec >>.work/logs/fallback.log 2>&1
for stage in more last; do
  "$PY" -Bu code/queue_s1a.py "$stage" >>".work/logs/$stage.log" 2>&1 &
  gen=$!
  while [[ ! -f ".work/$stage.json" ]]; do
    kill -0 "$gen" || exit 1
    sleep 1
  done
  bash code/start.sh "score_$stage"
  wait "$gen"
done
"$PY" -Bu code/policy.py
