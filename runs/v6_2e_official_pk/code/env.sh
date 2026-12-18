set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export R=$V6/runs/v6_2e_official_pk
export JOB=$R BIG="${CACHE_ROOT:?Set the local SigmaDesign v6 cache root}"/v6_2e_official_pk
export OLD=$V6/runs/v6_1a_geom_and_e2e PRE=$V6/runs/v6_2a_bare_port_union
export LINK=$V6/runs/v6_2d_linker_c1b DECO=$V6/runs/v6_2d_deco_ft
export TMPDIR=$R/tmp MPLCONFIGDIR=$R/tmp/mpl XDG_CACHE_HOME=$R/tmp TORCH_HOME=$R/tmp/torch
export SIGMADOCK_CACHE=$BIG/igso_cache CUDA_CACHE_PATH=$R/tmp/cuda TRITON_CACHE_DIR=$R/tmp/triton NUMBA_CACHE_DIR=$R/tmp/numba
export ROOT=$FINAL PREV=$V5/experiments/2026-12/16/c0_unseen_official_promotion/run_160847
export OFF=$PREV HOLD=$V5/experiments/2026-12/16/fresh_holdout_tree_rewind/run_131425
export BASE=$V5/2026-12/14/native_condition_joint_retest HIST=$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134
export ARCHIVE=$V5/experiments/2026-12/16/dual_force_repulsion_probe/run_174455 OUT=$BIG/official
export PYTHONPATH="$R/code:$OLD/code:$LINK/code:$V6/runs/v6_2c_deco_v15/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts:$V6/runs/v6_2b_geom_cache/code"
unset PYTHONOPTIMIZE
