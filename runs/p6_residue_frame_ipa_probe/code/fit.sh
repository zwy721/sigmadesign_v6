#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p6.lock"
flock -n 9
test ! -e STOP.json
if compgen -G 'STOP_*.json' >/dev/null; then exit 1; fi
sha256sum --quiet -c code/FIT.sha256
if [[ ! -s SPLIT_AUDIT.json ]]; then
    "$PY" -B -u code/data6.py
fi
sha256sum --quiet -c code/FIT.sha256
"$PY" -B -u code/launch6.py
