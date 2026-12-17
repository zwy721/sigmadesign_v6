set -euo pipefail
cd "$(dirname "$0")/../.."
source runs/v6_2a_bare_port_union/env.sh
"$PY" -B -c 'import os,json; d=json.load(open(os.environ["R"]+"/BANK_AUDIT.json")); assert d["static_gate"] and d["chemistry_gate"] and not d["new_clashes"]'
export CUDA_VISIBLE_DEVICES=0
trap 'echo "failed line $LINENO" >> "$R/logs/stop.log"' ERR
if [[ ${1:-all} == all ]]; then
  OUT="$R/tmp/timed_control" "$PY" -B -u "$R/code/sample_timed.py" control >>"$R/logs/control.log" 2>&1
fi
if [[ ${1:-all} != head ]]; then
  "$PY" -B -u "$R/code/sample_timed.py" union >>"$R/logs/union.log" 2>&1
fi
"$PY" -B -u "$R/code/head.py" >>"$R/logs/head.log" 2>&1
