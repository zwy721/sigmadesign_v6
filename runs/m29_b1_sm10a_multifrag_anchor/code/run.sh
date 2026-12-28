#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
sha256sum --quiet -c START267.sha256
"$PY" -Bu code/watch267.py
