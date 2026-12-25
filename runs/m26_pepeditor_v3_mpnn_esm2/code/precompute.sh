#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/pre.lock"
flock -n 9
test ! -e STOP.json
if [[ ! -f RECEPTORS.json ]]; then "$PY" -B -u code/metadata.py; fi
test -f RECEPTORS.json
while test ! -s .work/esm2/model.safetensors; do sleep 5; done
test ! -e STOP.json
export CUDA_VISIBLE_DEVICES=2
"$PY" -B -u code/embed.py
