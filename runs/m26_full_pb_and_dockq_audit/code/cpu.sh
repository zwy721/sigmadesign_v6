#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
mkdir -p .work
export TMPDIR="$PWD/.work" MPLCONFIGDIR="$PWD/.work/mpl" XDG_CACHE_HOME="$PWD/.work/cache"
case "$1" in
 preflight|full) runner="pb.py";;
 peptide) runner="peptide.py";;
 tables) runner="tables.py";;
 *) exit 1;;
esac
test -s code/"$runner"
tmux new-session -d -s "m26_public_$1" -c "$PWD" "export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 TMPDIR='$TMPDIR' MPLCONFIGDIR='$MPLCONFIGDIR' XDG_CACHE_HOME='$XDG_CACHE_HOME'; /home/zhouwanyao/anaconda3/envs/sigmadock/bin/python -Bu code/$runner $1 >>.work/$1.log 2>&1 && date >.work/$1.done"
