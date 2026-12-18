set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export CUDA_VISIBLE_DEVICES=3
export R=$V6/runs/v6_2d_deco_ft
export BIG="${CACHE_ROOT:?Set the local SigmaDesign v6 cache root}"/v6_2d_deco_ft
export CACHE_IN="${CACHE_ROOT:?Set the local SigmaDesign v6 cache root}"/v6_2b_geom_cache
export V15=$V6/runs/v6_2c_deco_v15
export OLD=$V6/runs/v6_1a_geom_and_e2e
export TMPDIR=$R/tmp MPLCONFIGDIR=$R/tmp/mpl XDG_CACHE_HOME=$R/tmp TORCH_HOME=$R/tmp/torch
export CUDA_CACHE_PATH=$R/tmp/cuda TRITON_CACHE_DIR=$R/tmp/triton NUMBA_CACHE_DIR=$R/tmp/numba
export SIGMADOCK_CACHE=$BIG/igso_cache
export PYTHONPATH="$R/code:$V15/code:$V6/runs/v6_2b_geom_cache/code:$OLD/code:$PYTHONPATH"
unset PYTHONOPTIMIZE
mkdir -p "$R/tmp" "$R/logs"
