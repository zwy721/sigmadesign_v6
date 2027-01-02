#!/bin/bash
set -euo pipefail
source code/env.sh
exec >>".work/logs/$2.log" 2>&1
export OUT="$BIG/engine_$2"
if [[ "$2" == lock ]]; then "$PY" -Bu code/inputs_s1a.py; fi
"$PY" -Bu "code/$1" "$2"
