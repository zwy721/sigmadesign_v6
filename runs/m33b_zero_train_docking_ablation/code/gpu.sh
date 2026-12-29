#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e FINAL_CHECKS.json
"$PY" -Bu code/audit.py
"$PY" -Bu code/graphs.py
"$PY" -Bu code/initial.py
"$PY" -Bu code/card.py
