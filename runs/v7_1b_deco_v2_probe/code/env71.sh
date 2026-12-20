set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export CACHE_ROOT=/data2/zhouwanyao/cache/sigmadesign_v6
export R=$V6/runs/v7_1b_deco_v2_probe BIG=$CACHE_ROOT/v7_1b_deco_v2_probe
export JOB=$R OUT=$BIG/engine ROOT=$FINAL PREV=$MIRROR OFF=$BIG/no_reference
export BASE=$V5/2026-12/14/native_condition_joint_retest HIST=$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134
export TMPDIR=$BIG/tmp MPLCONFIGDIR=$BIG/tmp/mpl XDG_CACHE_HOME=$BIG/tmp TORCH_HOME=$BIG/tmp/torch NUMBA_CACHE_DIR=$BIG/tmp/numba
export SIGMADOCK_CACHE=$BIG/igso_cache CUDA_CACHE_PATH=$BIG/tmp/cuda TRITON_CACHE_DIR=$BIG/tmp/triton TORCH_EXTENSIONS_DIR=$BIG/tmp/extensions
export A=$V6/runs/v6_4a_pocket_proposer OLD_BIG=$CACHE_ROOT/v6_4a_pocket_proposer
export U=$V6/runs/v6_4b_proposer_upgrade S=$V6/runs/v6_6a_prot_soft_repulsion
export E=$V6/runs/v6_4b_r1_eval30 DEV_ARCHIVE=$CACHE_ROOT/v6_4b_r1_eval30
export PYTHONPATH="$R/code:$A/code:$U/code:$S/code:$V6/runs/v6_2d_linker_c1b/code:$V6/runs/v6_2c_deco_v15/code:$V6/runs/v6_1a_geom_and_e2e/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts:$V6/runs/v6_2b_geom_cache/code"
unset PYTHONOPTIMIZE CROSSDOCKED_ROOT CROSSDOCKED_SPLIT
export Z=$V6/runs/v7_2_frag_critic_editor CACHE_IN=$CACHE_ROOT/v6_2b_geom_cache
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
