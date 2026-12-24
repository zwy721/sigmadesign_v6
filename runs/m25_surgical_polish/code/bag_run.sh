#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 8>>.work/bag.lock
flock -n 8
test ! -e STOP.json
test ! -e VAL_BAG.json
trap 'echo "Bag exit=$?";date -Is' EXIT
export CUDA_VISIBLE_DEVICES=5
"$PY" -B -u code/bag.py
