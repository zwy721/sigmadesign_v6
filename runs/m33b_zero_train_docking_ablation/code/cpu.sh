#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test -s .work/audit.json
"$PY" -Bu code/blind.py
"$PY" -Bu code/redock.py
