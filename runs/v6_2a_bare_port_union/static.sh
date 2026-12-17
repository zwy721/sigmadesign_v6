set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/v6_2a_bare_port_union/env.sh
"$PY" -B -u "$R/code/static_gate.py" >"$R/logs/static.log" 2>&1
