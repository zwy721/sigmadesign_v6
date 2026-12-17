set -euo pipefail
source ./env.sh
export OLD=$V6/runs/v6_1a_geom_and_e2e
export R=$V6/runs/v6_2a_bare_port_union
export TMPDIR=$R/tmp MPLCONFIGDIR=$R/tmp/mpl XDG_CACHE_HOME=$R/tmp TORCH_HOME=$R/tmp/torch
export SIGMADOCK_CACHE=$R/tmp/igso_cache
mkdir -p "$R"/{tmp,logs,cases}
if [[ ! -d "$SIGMADOCK_CACHE" ]]; then cp -R "$FINAL/igso_cache" "$SIGMADOCK_CACHE"; fi
export CUDA_VISIBLE_DEVICES=""
export ROOT=$FINAL PREV=$V5/experiments/2026-12/16/c0_unseen_official_promotion/run_160847
export OFF=$PREV HOLD=$V5/experiments/2026-12/16/fresh_holdout_tree_rewind/run_131425
export BASE=$V5/2026-12/14/native_condition_joint_retest HIST=$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134
export ARCHIVE=$V5/experiments/2026-12/16/dual_force_repulsion_probe/run_174455
export OUT=$R/tmp/official
mkdir -p "$OUT"
export PYTHONPATH="$R/code:$OLD/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts"
