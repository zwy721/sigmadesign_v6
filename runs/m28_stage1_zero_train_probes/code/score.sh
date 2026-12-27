set -euo pipefail
source "$(dirname "$0")/b_env.sh"
exec 9>"$BIG/cpu.lock"
flock -n 9
sha256sum --quiet -c code/cpu.sha256
"$PY" -Bu code/boxes.py
"$PY" -Bu code/scoring.py
