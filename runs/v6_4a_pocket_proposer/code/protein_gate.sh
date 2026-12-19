#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec 9>"$R/tmp/gpu.lock"
flock -n 9
test ! -e "$R/ERROR.json"
test ! -e "$R/UNIT_TESTS.json"
rc=0
"$PY" -B -u "$R/code/protein4.py" >>"$R/logs/protein_gate.log" 2>&1 || rc=$?
nvidia-smi -i 3 --query-compute-apps=pid --format=csv,noheader > "$R/tmp/after_protein.csv"
tail -18 "$R/logs/protein_gate.log"
exit "$rc"
