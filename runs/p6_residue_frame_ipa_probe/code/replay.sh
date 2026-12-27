#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p6.lock"
flock 9
test -s SELECTION_LOCK.json
test ! -e STOP.json
if compgen -G 'STOP_*.json' >/dev/null; then exit 1; fi
sha256sum --quiet -c code/FIT.sha256
sha256sum --quiet -c code/BLIND.sha256
"$PY" -B -u code/replay6.py
