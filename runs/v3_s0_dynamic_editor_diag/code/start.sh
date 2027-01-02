#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
case "$1" in
  gate) cmd='inputs_s0.py' ;;
  final) cmd='finalize.py' ;;
  validate) cmd='validate_generated.py' ;;
  checks) cmd='checks.py' ;;
  tail) cmd='queue_tail.py' ;;
  delete_tables) cmd='delete_tables.py' ;;
  early) cmd='pb_first.py' ;;
  oracle) cmd='oracle_s0.py' ;;
  tables) cmd='baseline_tables.py' ;;
  ports) cmd='ports.py' ;;
  score_t3|score_rule|score_oracle|score_backfill) cmd='score_s0.py' ;;
  plan) cmd='plan.py' ;;
  audit) cmd='replay.py' ;;
  diag|rule|t3|fill5|fill6) cmd='launch_s0.py' ;;
  *) exit 2;;
esac
tmux -S "$BIG/s" -f /dev/null new-session -d -s "v3_s0_$1" -c "$R" "bash code/job.sh $cmd $1"
