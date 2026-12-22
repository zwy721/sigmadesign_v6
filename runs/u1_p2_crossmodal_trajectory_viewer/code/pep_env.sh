set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export P2="$V6/runs/p2_peptide_interfrag_probe"
export R="$V6/runs/u1_p2_crossmodal_trajectory_viewer" O="$V6/runs/p0_peptide_feasibility_probe" H="$V6/runs/u1_unified_smallmol"
export P1="$V6/runs/p1_peptide_coarse_covalent_probe"
export BIG="$R/.work" JOB="$R" CACHE_ROOT=/data2/zhouwanyao/cache/sigmadesign_v6
export A="$V6/runs/v6_4a_pocket_proposer" U="$V6/runs/v6_4b_proposer_upgrade" S="$V6/runs/v6_6a_prot_soft_repulsion"
export TMPDIR="$BIG" MPLCONFIGDIR="$BIG/mpl" XDG_CACHE_HOME="$BIG" TORCH_HOME="$BIG/torch" NUMBA_CACHE_DIR="$BIG/numba"
export SIGMADOCK_CACHE="$BIG/igso" CUDA_CACHE_PATH="$BIG/cuda" TRITON_CACHE_DIR="$BIG/triton" TORCH_EXTENSIONS_DIR="$BIG/extensions"
export CROSSDOCKED_ROOT="$BIG/blocked" CROSSDOCKED_SPLIT="$BIG/blocked"
export OFF="$BIG/blocked"
export PYTHONPATH="$R/code:$P2/code:$P1/code:$O/code:$H/code:$S/code:$PYTHONPATH"
unset PYTHONOPTIMIZE
mkdir -p "$BIG" "$R/logs"
cd "$R"
