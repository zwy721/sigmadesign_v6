set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2b.lock"
flock -n 9
sha256sum --quiet -c code/gate.sha256 code/diagnostic.sha256
test ! -f DIAGNOSTIC.json
"$PY" -Bu code/diagnose31.py
