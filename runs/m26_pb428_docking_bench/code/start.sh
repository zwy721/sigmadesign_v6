#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
source env.sh
export R="$V6/runs/m26_pb428_docking_bench"
cd "$R"
mkdir -p .work
export TMPDIR="$R/.work" MPLCONFIGDIR="$R/.work/mpl" XDG_CACHE_HOME="$R/.work/cache" TORCH_HOME="$R/.work/torch"
export SIGMADOCK_CACHE="$R/.work/igso"
export PYTHONPATH="$R/code:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT"
case "$1" in
 preflight|full|report) ;;
 *) exit 2;;
esac
test -s code/bench.py
if [[ "$1" == full ]];then
 test -s PREFLIGHT_PB428.json
fi
tmux new-session -d -s "pb428_$1" -c "$R" "exec '$PY' -Bu code/bench.py $1 >>.work/$1.log 2>&1"
