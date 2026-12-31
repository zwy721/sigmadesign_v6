#!/bin/bash
# Clean run with the pinned local m32 inputs. Start in a fresh copy without existing outputs.
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e .work/queue.started
test ! -e FINAL_CHECKS.json
touch .work/queue.started
"$PY" -Bu code/stage.py
"$PY" -Bu code/graphs.py
"$PY" -Bu code/legacy.py stage
"$PY" -Bu code/legacy.py
"$PY" -Bu code/launch.py
"$PY" -Bu code/score_cd.py
"$PY" -Bu code/rank.py
"$PY" -Bu code/redock.py
"$PY" -Bu code/priors.py
"$PY" -Bu code/final34.py
"$PY" -Bu code/statistics34.py
sha256sum -c ARTIFACTS.sha256
