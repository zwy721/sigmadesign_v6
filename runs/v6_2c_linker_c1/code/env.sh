set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export CUDA_VISIBLE_DEVICES=4 CUDA_DEVICE_ORDER=PCI_BUS_ID NVIDIA_TF32_OVERRIDE=0
export JOB="$V6/runs/v6_2c_linker_c1" BIG="${CACHE_ROOT:?Set CACHE_ROOT to the absolute parent of v6_2b_geom_cache}/v6_2c_linker_c1"
export BASE="$V5/2026-12/14/native_condition_joint_retest" ROOT="$FINAL"
export HIST="$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134" PREV="$MIRROR" OUT="$BIG/sampler"
export PYTHONPATH="$JOB/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts:$V6/runs/v6_2b_geom_cache/code"
export TMPDIR="$JOB/tmp" MPLCONFIGDIR="$JOB/tmp/mpl" XDG_CACHE_HOME="$JOB/tmp" TORCH_HOME="$JOB/tmp/torch" CUDA_CACHE_PATH="$JOB/tmp/cuda"
export SIGMADOCK_CACHE="$JOB/tmp/igso_cache" TORCH_EXTENSIONS_DIR="$JOB/tmp/extensions" TRITON_CACHE_DIR="$JOB/tmp/triton"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
if [[ ! -d "$SIGMADOCK_CACHE" ]]; then cp -R "$FINAL/igso_cache" "$SIGMADOCK_CACHE"; fi
