set -euo pipefail
source "$(dirname "$0")/env71.sh"
exec >>"$R/logs/replay.log" 2>&1
exec 9>"$BIG/replay.lock"
flock -n 9
while ! test -f "$R/DONE_1.json";do
    test ! -f "$R/STOP.json"
    sleep 20
done
test ! -f "$R/STOP.json"
export CUDA_VISIBLE_DEVICES=3
exec "$PY" -B -u "$R/code/replay71.py"
