set -euo pipefail
source "$(dirname "$0")/env71.sh"
exec >>"$R/logs/finish.log" 2>&1
exec 9>"$BIG/finish.lock"
flock -n 9
while ! test -f "$R/DONE_2_gpu.json";do
    test ! -f "$R/STOP.json"
    sleep 30
done
test ! -f "$R/STOP.json"
test -z "$CUDA_VISIBLE_DEVICES"
"$PY" -B -u "$R/code/score71.py"
"$PY" -B -u "$R/code/report71.py"
cd "$R"
sha256sum --quiet -c ARTIFACTS.sha256
export SIGMADESIGN_GITHUB_HOSTS=/tmp/sigma-redenoise-publish.wkeTyY2G/repo/.git/github_hosts
exec bash "$R/code/publish.sh"
