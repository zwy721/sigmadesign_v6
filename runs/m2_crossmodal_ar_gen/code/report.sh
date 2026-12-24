#!/usr/bin/env bash
set -euo pipefail
test "$#" = 0
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test -s DECISION_LOCK.json
exec 9>>"$BIG/m2.lock"
flock -n 9
for f in shard0 shard1 shard2; do test -s "$BIG/$f.done"; done
# The statistics phase verifies the scoring journal and generation lock digests.
phases=(stats_m2 report_m2 verify_m2)
if [[ ! -s SCORING.json ]];then phases=(scoring_m2 "${phases[@]}");fi
for phase in "${phases[@]}"; do
    "$PY" -B -u "code/$phase.py" 2>&1 | tee -a "logs/$phase.log"
done
sha256sum --quiet -c ARTIFACTS.sha256
