set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2a.lock"
flock 9
sha256sum --quiet -c code/gate.sha256 code/fit.sha256 code/dev.sha256 code/report.sha256
test -f EARLY_TRIGGER.json
"$PY" -Bu code/report30.py
"$PY" -Bu code/artifacts30.py
sha256sum --quiet -c ARTIFACTS.sha256
