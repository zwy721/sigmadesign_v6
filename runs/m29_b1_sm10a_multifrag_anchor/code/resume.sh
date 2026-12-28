#!/usr/bin/env bash
set -euo pipefail
test "$#" -eq 0
source "$(dirname "$0")/env.sh"
test -s .work/progress.pt
test -s GATE0.json
bash code/gpu.sh
