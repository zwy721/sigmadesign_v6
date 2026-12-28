set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2a.lock"
flock 9
sha256sum --quiet -c code/gate.sha256 code/fit.sha256 code/dev.sha256
"$PY" -Bu -c 'from panel30 import *; locked();pinned();dependencies();panels()'
if ! test -f EARLY_TRIGGER.json; then
    "$PY" -Bu code/card.py dev30 0
    "$PY" -Bu code/score30.py 0
fi
additional=$("$PY" -Bu -c 'from panel30 import *; locked();print(int(read("EARLY_TRIGGER.json")["triggered"]))')
if [ "$additional" = 1 ]; then
    "$PY" -Bu code/card.py dev30 1
    "$PY" -Bu code/score30.py 1
fi
