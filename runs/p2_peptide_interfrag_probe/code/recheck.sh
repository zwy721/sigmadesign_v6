#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
unset P2_SECONDARY
exec 9>"$BIG/p2.lock"
# Acquire the same experiment lock before even considering GPU selection.
flock -w 2400 9
test -s INTERFRAG_GATE.json
test -s "$BIG/C_Inter.json"
test -s "$BIG/Bplus_Inter.json"
test -s "$BIG/Bplus_NoInter.json"
test ! -e INITIAL_RECHECK.json
"$PY" -B -u code/recheck_p2.py 2>&1 | tee -a logs/recheck.log
