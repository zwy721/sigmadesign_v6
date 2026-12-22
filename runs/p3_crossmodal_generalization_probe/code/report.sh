#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -z "$CUDA_VISIBLE_DEVICES"
test -s DECISION_LOCK.json
test -s .work/completed.json
test ! -e STOP.json
if [[ ! -s SM_GRAPH_AUDIT.json ]]; then "$PY" -B code/cache_check.py; fi
"$PY" -B code/analysis_p3.py
"$PY" -B code/verify_p3.py
sha256sum --quiet -c ARTIFACTS.sha256
