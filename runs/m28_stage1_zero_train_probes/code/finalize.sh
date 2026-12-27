set -euo pipefail
source "$(dirname "$0")/b_env.sh"
exec 9>"$BIG/final.lock"
flock -n 9
test -s task1b/SCORED.json
bash code/tables_a.sh
"$PY" -B code/check_run.py
"$PY" -B code/tables_b.py
"$PY" -B code/transitions.py
"$PY" -B code/final_checks.py
sha256sum --quiet -c ARTIFACTS.sha256
