#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -B code/test_c.py
"$PY" -B code/splice.py
if [[ ! -f .work/recheck/4/tests.json || ! -f .work/recheck/0/tests.json ]]; then
    "$PY" -Bu code/recheck_c.py
fi
"$PY" -Bu code/finish.py
"$PY" -B code/tables_c.py
sha256sum -c ARTIFACTS.sha256
