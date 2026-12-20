set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
unset PYTHONOPTIMIZE
export CACHE_ROOT=/data2/zhouwanyao/cache/sigmadesign_v6
export R="$V6/runs/v7_1a_linker_dir_v2" BIG="$CACHE_ROOT/v7_1a_linker_dir_v2"
export A="$V6/runs/v6_4a_pocket_proposer" E="$V6/runs/v6_4b_r1_eval30" OLD="$V6/runs/v6_6a_prot_soft_repulsion"
export DEV_ARCHIVE="$CACHE_ROOT/v6_4b_r1_eval30" U="$V6/runs/v6_4b_proposer_upgrade" OLD_BIG="$CACHE_ROOT/v6_4a_pocket_proposer"
export JOB="$R" OUT="$BIG/engine" ROOT="$FINAL" PREV="$MIRROR" OFF="$BIG/no_reference_access"
export BASE="$V5/2026-12/14/native_condition_joint_retest" HIST="$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134"
export TMPDIR="$BIG/tmp" MPLCONFIGDIR="$BIG/tmp/mpl" XDG_CACHE_HOME="$BIG/tmp" TORCH_HOME="$BIG/tmp/torch" NUMBA_CACHE_DIR="$BIG/tmp/numba"
export SIGMADOCK_CACHE="$BIG/tmp/igso_cache" CUDA_CACHE_PATH="$BIG/tmp/cuda" TRITON_CACHE_DIR="$BIG/tmp/triton" TORCH_EXTENSIONS_DIR="$BIG/tmp/extensions"
export PYTHONPATH="$R/code:$OLD/code:$A/code:$U/code:$V6/runs/v6_2d_linker_c1b/code:$V6/runs/v6_2c_deco_v15/code:$V6/runs/v6_1a_geom_and_e2e/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts:$V6/runs/v6_2b_geom_cache/code"
