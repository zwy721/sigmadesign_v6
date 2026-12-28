set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2a.lock"
flock 9
sha256sum --quiet -c code/gate.sha256 code/fit.sha256
test ! -f DECISION_LOCK.json
"$PY" -Bu -c 'from audit30 import *; verify(); check(read("GATE0.json")["passed"],"Gate-0"); pinned(); dependencies()'
"$PY" -Bu code/card.py fit30
