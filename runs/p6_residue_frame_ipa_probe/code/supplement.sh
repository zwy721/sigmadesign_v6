#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/p6.lock"
flock 9
test ! -e STOP.json
test -s "$BIG/complete.json"
sha256sum --quiet -c code/FIT.sha256
sha256sum --quiet -c code/BLIND.sha256
sha256sum --quiet -c code/CPU.sha256
sha256sum --quiet -c ARTIFACTS.sha256
"$PY" -B -u code/blind_audit.py
"$PY" -B -u code/paired_bb.py
sha256sum --quiet -c ARTIFACTS.sha256
