#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test -s DECISION_LOCK.json
exec 9>>"$BIG/m1.lock"
flock -n 9
for f in shard0 shard1 shard2; do test -s "$BIG/$f.done"; done
for phase in scoring_m1 stats_m1 report_m1 verify_m1; do
    "$PY" -B -u "code/$phase.py" 2>&1 | tee -a "logs/$phase.log"
done
sha256sum --quiet -c ARTIFACTS.sha256
