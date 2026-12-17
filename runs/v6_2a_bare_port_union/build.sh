set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/v6_2a_bare_port_union/env.sh
"$PY" -B -u "$R/code/build.py" >"$R/logs/build.log" 2>&1
bash "$R/static.sh"
