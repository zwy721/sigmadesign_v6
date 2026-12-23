#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -z "$CUDA_VISIBLE_DEVICES"
test -s DECISION_LOCK.json
test -s .work/complete.json
test ! -e STOP.json
"$PY" -B code/report5.py
"$PY" -B code/verify5.py
sha256sum --quiet -c ARTIFACTS.sha256
