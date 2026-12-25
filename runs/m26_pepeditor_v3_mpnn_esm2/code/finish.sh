#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
test ! -e STOP.json
test -s SCORING.json
export CUDA_VISIBLE_DEVICES=
if [[ ! -s NULL_ESM_CHECK.json ]]; then "$PY" -B -u code/null26.py; fi
for part in stats26 report26 verify26; do
    "$PY" -B -u "code/$part.py"
done
sha256sum --quiet -c ARTIFACTS.sha256
