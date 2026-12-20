set -euo pipefail
source "$(dirname "$0")/env71.sh"
test ! -L "$BIG"
test ! -e "$R/STOP.json"
mkdir -p "$BIG/tmp" "$BIG/val"
exec >>"$R/logs/train.log" 2>&1
exec 9>"$BIG/train.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=3
exec "$PY" -B -u "$R/code/train71.py"
