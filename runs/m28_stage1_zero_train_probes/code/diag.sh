set -euo pipefail
source "$(dirname "$0")/b_env.sh"
exec 9>"$BIG/b.lock"
flock -n 9
sha256sum --quiet -c code/upstream.sha256 code/diag.sha256
"$PY" -Bu code/panels.py
"$PY" -Bu code/diagnose.py
