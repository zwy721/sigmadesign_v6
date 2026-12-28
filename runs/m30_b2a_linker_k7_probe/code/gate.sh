set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2a.lock"
flock -n 9
sha256sum --quiet -c code/gate.sha256
test ! -f GATE0.json
"$PY" -Bu code/audit30.py
"$PY" -Bu code/card.py gate30
