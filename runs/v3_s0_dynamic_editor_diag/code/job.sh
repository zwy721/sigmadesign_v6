#!/bin/bash
set -euo pipefail
source code/env.sh
exec >>".work/logs/$2.log" 2>&1
export OUT="$BIG/engine_$2"
if [[ "$2" == t3 ]]; then "$PY" -Bu code/tier3.py; fi
if [[ "$2" == rule ]]; then "$PY" -Bu code/plan.py; fi
"$PY" -Bu "code/$1" "$2"
