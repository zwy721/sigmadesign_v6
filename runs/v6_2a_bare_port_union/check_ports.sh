set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/v6_2a_bare_port_union/env.sh
"$PY" -B -u "$R/code/no_pocket.py" > "$R/logs/no_pocket.log" 2>&1
for key in control union;do
  OUT="$R/tmp/diagnostic_$key" "$PY" -B -u "$R/code/explain_support.py" "$key" > "$R/logs/support_$key.log" 2>&1
done
