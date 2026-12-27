set -euo pipefail
source "$(dirname "$0")/b_env.sh"
exec 9>"$BIG/extra_cpu.lock"
flock -n 9
sha256sum --quiet -c code/cpu.sha256 code/extra.sha256
"$PY" -Bu code/extra_cpu.py
