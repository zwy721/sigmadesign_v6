#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
  fallback) exec tmux -S "$BIG/s" -f /dev/null new-session -d -s v3_s1a_fallback -c "$R" "bash code/fallback.sh" ;;
  inputs) task=inputs_s1a.py ;;
  recheck) task=pb_recheck.py ;;
  final) task=checks_s1a.py ;;
  verify) task=verify_s1a.py ;;
  extra|assist) task=parallel_score.py ;;
  ledger) task=ledger.py ;;
  winner) task=metrics.py ;;
  policy) task=policy.py ;;
  score_base|score_deco|score_more|score_last|score_upper) task=postscore.py ;;
  deco) task=decor_cpu.py ;;
  base|more|last|upper) task=queue_s1a.py ;;
  plan) task=geometry_s1a.py ;;
  heads|smoke) task=launch.py ;;
  diagnose) task=diagnose.py ;;
  lock) task=lock.py ;;
  *) exit 2 ;;
esac
tmux -S "$BIG/s" -f /dev/null new-session -d -s "v3_s1a_$1" -c "$R" "bash code/job.sh $task $1"
