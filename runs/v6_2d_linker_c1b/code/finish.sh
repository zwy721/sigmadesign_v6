#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# No GPU context. Wait for the protected training process and its EXIT hook.
while ! test -f "$JOB/EXIT_CODE"; do
    if grep -q '"phase": "stopped"' "$JOB/STATE.json"; then exit 1; fi
    sleep 30
done
test "$(cat "$JOB/EXIT_CODE")" = 0
while ! test -s "$JOB/PROCESSES_AFTER.csv"; do sleep 1; done
"$PY" -B -u "$JOB/code/finalize_c1b.py"
