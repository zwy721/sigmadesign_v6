set -euo pipefail
source "$(dirname "$0")/b_env.sh"
exec 9>"$BIG/recover.lock"
flock -n 9
sha256sum --quiet -c code/upstream.sha256 code/diag.sha256 code/B.sha256 code/resume.sha256
"$PY" -B code/directories.py
"$PY" -Bu code/resume.py
