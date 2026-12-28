#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -f GATE0.json
test ! -f .work/progress.pt
"$PY" -Bu code/inventory.py
"$PY" -Bu code/pool.py
cp SPLIT_AUDIT.json .work/precanonical_audit.json
cp .work/rows.json .work/precanonical_rows.json
"$PY" -Bu code/canonical.py
"$PY" -Bu code/pool.py replay
"$PY" -Bu code/pb_keys.py
"$PY" -Bu code/check_bare.py
"$PY" -Bu code/recheck.py
"$PY" -Bu code/pin.py
sha256sum --quiet -c START267.sha256
