#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 7>>.work/blind.lock
flock 7
test ! -e STOP.json
test -s SCORING.json
trap 'echo "report exit=$?";date -Is' EXIT
for phase in stats_m2 report verify;do "$PY" -B -u "code/$phase.py";done
sha256sum --quiet -c ARTIFACTS.sha256
