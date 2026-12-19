set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="" NVIDIA_TF32_OVERRIDE=0
export CACHE_ROOT="${CACHE_ROOT:-/data2/$(id -un)/cache/sigmadesign_v6}"
export E=$V6/runs/v6_4b_r1_eval30 DEV_ARCHIVE=$CACHE_ROOT/v6_4b_r1_eval30
export R=$V6/runs/v6_6b_official100_prot_repulsion
export BIG=$R/tmp/work
export JOB=$R OUT=$BIG/engine ROOT=$FINAL PREV=$MIRROR
export BASE=$V5/2026-12/14/native_condition_joint_retest HIST=$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134
export TMPDIR=$R/tmp MPLCONFIGDIR=$R/tmp/mpl XDG_CACHE_HOME=$R/tmp TORCH_HOME=$R/tmp/torch NUMBA_CACHE_DIR=$R/tmp/numba
export SIGMADOCK_CACHE=$R/tmp/igso_cache CUDA_CACHE_PATH=$R/tmp/cuda TRITON_CACHE_DIR=$R/tmp/triton TORCH_EXTENSIONS_DIR=$R/tmp/extensions
export A=$V6/runs/v6_4a_pocket_proposer OLD_BIG=$CACHE_ROOT/v6_4a_pocket_proposer
export U=$V6/runs/v6_4b_proposer_upgrade
export Y=$V6/runs/v6_6a_prot_soft_repulsion O=$V6/runs/v6_5_official100_denovo
export PYTHONPATH="$R/code:$A/code:$Y/code:$U/code:$V6/runs/v6_2d_linker_c1b/code:$V6/runs/v6_2c_deco_v15/code:$V6/runs/v6_1a_geom_and_e2e/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts:$V6/runs/v6_2b_geom_cache/code"
export OFF=$R/tmp/no_references
unset PYTHONOPTIMIZE
