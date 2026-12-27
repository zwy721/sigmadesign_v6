#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p6.lock"
flock 9
test ! -e STOP.json
test -s "$BIG/complete.json"
sha256sum --quiet -c code/FIT.sha256
sha256sum --quiet -c code/BLIND.sha256
for stage in score6 report6 verify6; do
    "$PY" -B -u "code/$stage.py"
done
sha256sum --quiet -c ARTIFACTS.sha256
