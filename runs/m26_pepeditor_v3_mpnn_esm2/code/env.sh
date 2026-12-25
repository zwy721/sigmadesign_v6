set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source ./env.sh
export R="$V6/runs/m26_pepeditor_v3_mpnn_esm2" H="$V6/runs/u1_unified_smallmol"
export O="$V6/runs/p0_peptide_feasibility_probe" P1="$V6/runs/p1_peptide_coarse_covalent_probe" P2="$V6/runs/p2_peptide_interfrag_probe"
export P3="$V6/runs/p3_crossmodal_generalization_probe"
export P4="$V6/runs/p4_shortpep_protfrag_litmus"
export P5="$V6/runs/p5_peptide_only_3gpu_showdown"
unset NVIDIA_TF32_OVERRIDE
export BIG="$R/.work" JOB="$R" CACHE_ROOT=/data2/zhouwanyao/cache/sigmadesign_v6
export A="$V6/runs/v6_4a_pocket_proposer" U="$V6/runs/v6_4b_proposer_upgrade" S="$V6/runs/v6_6a_prot_soft_repulsion"
export E="$V6/runs/v6_4b_r1_eval30" Z="$V6/runs/v7_2_frag_critic_editor"
export TMPDIR="$BIG" MPLCONFIGDIR="$BIG/mpl" XDG_CACHE_HOME="$BIG" TORCH_HOME="$BIG/torch" NUMBA_CACHE_DIR="$BIG/numba"
export SIGMADOCK_CACHE="$BIG/igso" CUDA_CACHE_PATH="$BIG/cuda" TRITON_CACHE_DIR="$BIG/triton" TORCH_EXTENSIONS_DIR="$BIG/extensions"
export CROSSDOCKED_ROOT="$BIG/blocked" CROSSDOCKED_SPLIT="$BIG/blocked"
export ROOT="$FINAL" PREV="$MIRROR" OFF="$BIG/blocked" OUT="$BIG/engine"
export BASE="$V5/2026-12/14/native_condition_joint_retest" HIST="$V5/experiments/2026-12/16/tree_dp_template_refresh/run_234134"
export PYTHONPATH="$R/code:$V6/runs/m25_surgical_polish/code:$P3/code:$P2/code:$P1/code:$O/code:$H/code:$Z/code:$A/code:$U/code:$S/code:$V6/runs/v6_2d_linker_c1b/code:$V6/runs/v6_2c_deco_v15/code:$V6/runs/v6_1a_geom_and_e2e/code:$V6/runs/v6_2b_geom_cache/code:$V6:$FINAL/patch:$FINAL/code:$BASE/scripts:$V5/experiments/2026-12/14/independent_system_audit:$V5:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$V5/experiments/2026-12/13/edge_score_calibration/scripts"
unset PYTHONOPTIMIZE
mkdir -p "$BIG" "$R/logs"
cd "$R"
export HF_HOME="$BIG/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
