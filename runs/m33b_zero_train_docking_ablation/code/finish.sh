#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -B code/test_physics.py
"$PY" -B code/finish.py
"$PY" -B code/metrics.py
sha256sum -c ARTIFACTS.sha256
