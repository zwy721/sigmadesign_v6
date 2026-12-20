set -euo pipefail
source "$(dirname "$0")/env71.sh"
trap 'echo "handover failure on line $LINENO"' ERR
exec >>"$R/logs/switch3.log" 2>&1
test ! -e "$R/STOP.json"
test -f "$R/DONE_split.json"
if tmux has-session -t "=sd_v71b_deco_gpu4" 2>/dev/null; then exit 1; fi
if tmux has-session -t '=sd_v71b_replay_gpu4' 2>/dev/null; then
    pid=$(tmux display-message -p -t sd_v71b_replay_gpu4 '#{pane_pid}')
    grep -aFq "runs/v7_1b_deco_v2_probe/code/replay.sh" "/proc/$pid/cmdline"
    tmux kill-session -t '=sd_v71b_replay_gpu4'
fi
date
echo "GPU 3 requested. Retaining audited split, separate CPU queue and all existing checkpoints."
bash "$R/code/train.sh"
test -e "$R/DONE_1.json"
exec bash "$R/code/replay.sh"
