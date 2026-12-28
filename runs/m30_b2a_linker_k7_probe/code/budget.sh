set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2a.lock"
flock 9
sha256sum --quiet -c code/gate.sha256 code/fit.sha256
"$PY" -Bu code/budget30.py
