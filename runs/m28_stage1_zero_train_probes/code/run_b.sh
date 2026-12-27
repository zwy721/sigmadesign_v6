#!/usr/bin/env bash
# Fresh run after the source/trajectory audit. Emit a ledger also for disconnected outcomes.
set -euo pipefail
source "$(dirname "$0")/b_env.sh"
test -s task1b/CODE_AND_TRAJ_AUDIT.json
sha256sum --quiet -c code/diag.sha256 code/B.sha256 code/resume.sha256
"$PY" -B code/directories.py
bash code/launch_b.sh
