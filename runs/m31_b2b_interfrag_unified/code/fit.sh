set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2b.lock"
flock 9
sha256sum --quiet -c code/gate.sha256 code/fit.sha256
test ! -e DECISION_LOCK.json
"$PY" -Bu -c 'from decision31 import approved;approved()'
"$PY" -Bu code/card.py fit31
